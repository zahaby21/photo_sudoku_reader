"""Local desktop interface for recognition, backtracking and photo overlays."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import shutil
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2 as cv
import joblib
import numpy as np
from PIL import Image, ImageTk

from .checkpoint import read_photo, write_image
from .models import recognize
from .solver import solve, validate
from .vision import overlay
from .pipeline import read_board
from .trace_ui import SolutionWindow

ROOT = Path(__file__).resolve().parents[1]
BG, CARD, INK, MUTED = '#f1f5f4', '#ffffff', '#183d37', '#647771'
ACCENT, GREEN, BORDER = '#187563', '#17834b', '#d9e4df'


class PhotoSession:
    """UI-independent state; inference never reads dataset labels or solutions."""

    def __init__(self, model_path=None):
        self.model_path = Path(model_path or ROOT / 'artifacts/models.joblib')
        self.bundle = None
        self.clear()

    def clear(self):
        self.path = self.original = self.result = self.recognized = None
        self.givens = self.solution = self.solved_image = None
        self.assisted = False
        self.review_cells = []
        self.trace = []

    def load(self, path):
        self.clear()
        image = read_photo(path)
        if self.bundle is None:
            if not self.model_path.exists():
                raise ValueError('Trained model missing. Run python tools/train_evaluate.py first.')
            self.bundle = joblib.load(self.model_path)
        read = read_board(image, self.bundle['models'][self.bundle['selected']])
        if read['result'] is None:
            raise ValueError(read['error'])
        result, board = read['result'], read['board']
        self.mode = read['mode']
        self.review_cells = read['review_cells']
        self.path, self.original, self.result = Path(path), image, result
        self.recognized, self.givens = board.copy(), board.copy()
        return board.copy()

    def invalidate_solution(self):
        self.solution = self.solved_image = None
        self.trace = []

    def solve_current(self, board, with_trace=False, confirmed=False):
        self.invalidate_solution()
        if self.original is None:
            raise ValueError('Open a photo before solving.')
        givens = validate(board).copy()
        if self.review_cells and not confirmed:
            raise ValueError('Confirm the cells with faint marks before solving.')
        steps = [] if with_trace else None
        solution = solve(givens, trace=steps, order='row-major' if with_trace else 'mrv')
        shown = overlay(self.original, self.result, givens, solution)
        self.givens, self.solution, self.solved_image = givens, solution, shown
        self.assisted = bool(self.review_cells) or not np.array_equal(givens, self.recognized)
        self.trace = steps or []
        return solution.copy()

    def save(self, path):
        if self.solved_image is None:
            raise ValueError('Solve the current photo before saving.')
        path = Path(path)
        if path.suffix.lower() not in {'.png', '.jpg', '.jpeg'}:
            raise ValueError('Save the image as PNG or JPEG.')
        write_image(path, self.solved_image)


class SudokuApp:
    def __init__(self, root):
        self.root = root
        self.session = PhotoSession()
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.future = None
        self.busy = self.setting_board = False
        self.photo_ref = None
        self.resize_job = None
        self.trace_window = None
        self.view = tk.StringVar(value='Original photo')
        root.title('Photo Sudoku Reader')
        root.geometry('1240x850')
        root.minsize(1060, 790)
        root.configure(bg=BG)
        root.protocol('WM_DELETE_WINDOW', self.close)
        style = ttk.Style(root)
        style.theme_use('clam')
        style.configure('TButton', font=('Segoe UI', 10), padding=(12, 9))
        style.configure('Accent.TButton', background=ACCENT, foreground='white',
                        font=('Segoe UI Semibold', 11), padding=(12, 12))
        style.map('Accent.TButton', background=[('active', '#105e50'), ('disabled', '#a8bdb6')])
        style.configure('TCombobox', padding=5)
        self.build()
        self.update_controls()

    def label(self, parent, text, size=10, color=INK, **kwargs):
        return tk.Label(parent, text=text, font=('Segoe UI', size), fg=color,
                        bg=parent.cget('bg'), **kwargs)

    def build(self):
        header = tk.Frame(self.root, bg=INK, padx=28, pady=18)
        header.pack(fill='x')
        self.label(header, 'PHOTO SUDOKU READER', 22, 'white').pack(anchor='w')
        self.label(header, 'Open a photo. Check the digits. Solve it on the original image.',
                   11, '#c3ddd4').pack(anchor='w', pady=(5, 0))
        body = tk.Frame(self.root, bg=BG, padx=20, pady=20)
        body.pack(fill='both', expand=True)
        left = tk.Frame(body, bg=CARD, padx=20, pady=18, width=360,
                        highlightbackground=BORDER, highlightthickness=1)
        left.pack(side='left', fill='y', padx=(0, 16))
        left.pack_propagate(False)
        self.label(left, '01  OPEN YOUR PUZZLE', 11).pack(anchor='w')
        actions = tk.Frame(left, bg=CARD)
        actions.pack(fill='x', pady=(10, 5))
        self.open_button = ttk.Button(actions, text='Open photo…', command=self.choose_photo)
        self.open_button.pack(side='left', fill='x', expand=True)
        self.example_button = ttk.Button(actions, text='Try sample', command=self.load_example)
        self.example_button.pack(side='left', padx=(8, 0))
        self.file_text = self.label(left, 'JPEG or PNG · processed on this computer', 9, MUTED,
                                    wraplength=315, justify='left')
        self.file_text.pack(anchor='w', pady=(4, 10))
        self.label(left, '02  CHECK THE GIVEN DIGITS', 11).pack(anchor='w')
        self.label(left, 'Correct a cell if needed. Leave empty cells blank.',
                   9, MUTED).pack(anchor='w', pady=(5, 12))
        board_frame = tk.Frame(left, bg=INK, padx=2, pady=2)
        board_frame.pack(anchor='center')
        self.cells, self.variables = [], []
        valid = (self.root.register(lambda value: value == '' or (len(value) == 1 and value in '123456789')), '%P')
        for r in range(9):
            entries, variables = [], []
            for c in range(9):
                variable = tk.StringVar()
                entry = tk.Entry(board_frame, textvariable=variable, width=2,
                                 font=('Segoe UI Semibold', 16), justify='center',
                                 relief='flat', bd=0, bg='#f5f8f6', fg=INK,
                                 disabledbackground='#f5f8f6', disabledforeground=INK,
                                 validate='key', validatecommand=valid,
                                 highlightthickness=1, highlightbackground=BORDER,
                                 highlightcolor=ACCENT, selectbackground='#bbded0')
                entry.grid(row=r, column=c, ipady=3,
                           padx=(0, 3 if c in (2, 5) else 0),
                           pady=(0, 3 if r in (2, 5) else 0))
                entry.bind('<Up>', lambda e, r=r, c=c: self.focus_cell(r-1, c))
                entry.bind('<Down>', lambda e, r=r, c=c: self.focus_cell(r+1, c))
                entry.bind('<Left>', lambda e, r=r, c=c: self.focus_cell(r, c-1))
                entry.bind('<Right>', lambda e, r=r, c=c: self.focus_cell(r, c+1))
                variable.trace_add('write', self.edited)
                entries.append(entry)
                variables.append(variable)
            self.cells.append(entries)
            self.variables.append(variables)
        self.board_text = self.label(left, 'The recognized grid will appear here.', 9, MUTED)
        self.board_text.pack(anchor='w', pady=(10, 10))
        self.review_button = ttk.Button(left, text='Review givens', command=self.review_givens)
        self.review_button.pack(fill='x', pady=(0, 8))
        self.label(left, '03  FILL THE MISSING DIGITS', 11).pack(anchor='w')
        self.solve_button = ttk.Button(left, text='Solve with backtracking',
                                       style='Accent.TButton', command=self.solve_photo)
        self.solve_button.pack(fill='x', pady=(10, 8))
        self.save_button = ttk.Button(left, text='Save solved photo…', command=self.save_photo)
        self.save_button.pack(fill='x')
        right = tk.Frame(body, bg=CARD, padx=16, pady=14,
                         highlightbackground=BORDER, highlightthickness=1)
        right.pack(side='left', fill='both', expand=True)
        toolbar = tk.Frame(right, bg=CARD)
        toolbar.pack(fill='x', pady=(0, 12))
        self.label(toolbar, 'PHOTO WORKSPACE', 11).pack(side='left')
        self.trace_button = ttk.Button(toolbar, text='Show solution', command=self.show_solution)
        self.trace_button.pack(side='left', padx=(12, 0))
        self.selector = ttk.Combobox(toolbar, textvariable=self.view, state='readonly',
                                     width=19, values=['Original photo'])
        self.selector.pack(side='right')
        self.selector.bind('<<ComboboxSelected>>', lambda e: self.render_photo())
        self.canvas = tk.Canvas(right, bg='#e8eeeb', highlightthickness=0)
        self.canvas.pack(fill='both', expand=True)
        self.canvas.bind('<Configure>', self.schedule_render)
        self.status = self.label(right, 'Ready to open a photo', 11, INK, anchor='w')
        self.status.pack(fill='x', pady=(12, 3))
        self.detail = self.label(right, 'Use Open photo or Try sample to begin.', 10, MUTED,
                                 wraplength=650, justify='left', anchor='w')
        self.detail.pack(fill='x')
        self.label(right, 'Green digits are added by the solver; black digits are the original givens.',
                   9, MUTED, anchor='w').pack(fill='x', pady=(6, 0))
        self.progress = ttk.Progressbar(right, mode='indeterminate')
        self.progress.pack(fill='x', pady=(10, 0))

    def focus_cell(self, r, c):
        if 0 <= r < 9 and 0 <= c < 9:
            self.cells[r][c].focus_set()
        return 'break'

    def choose_photo(self):
        path = filedialog.askopenfilename(title='Open a Sudoku photograph',
                                          filetypes=[('Photos', '*.jpg *.jpeg *.png *.bmp *.webp'),
                                                     ('All files', '*.*')])
        if path:
            self.load_photo(path)

    def load_example(self):
        self.load_photo(ROOT / 'dataset/raw/puzzle_15_straight.jpg')

    def load_photo(self, path):
        self.close_trace()
        self.session.clear()
        self.set_board(np.zeros((9, 9), int))
        self.view.set('Original photo')
        self.selector.configure(values=['Original photo'])
        self.file_text.configure(text=Path(path).name)
        self.board_text.configure(text='Reading the cells…')
        self.render_photo()
        self.run_job(lambda: self.session.load(path), self.loaded,
                     'Reading your photo…', 'Finding the grid and recognizing the given digits.')

    def loaded(self, board):
        self.set_board(board)
        givens = int(np.count_nonzero(board))
        self.board_text.configure(text=f'{givens} givens · {81-givens} empty cells')
        self.selector.configure(values=['Original photo', 'Rectified grid'])
        self.status.configure(text='Grid recognized — ready to solve', fg=INK)
        detail = 'Check the grid at left, then choose Solve with backtracking.'
        if self.session.review_cells:
            detail = 'Check faint marks in ' + ', '.join(f'R{r}C{c}' for r, c in self.session.review_cells)
        self.detail.configure(text=detail)
        self.render_photo()

    def get_board(self):
        return np.array([[int(v.get()) if v.get() else 0 for v in row] for row in self.variables])

    def set_board(self, board, solution=False):
        self.setting_board = True
        try:
            for r in range(9):
                for c in range(9):
                    self.variables[r][c].set(str(board[r, c]) if board[r, c] else '')
                    color = GREEN if solution and self.session.givens[r, c] == 0 else INK
                    self.cells[r][c].configure(fg=color, disabledforeground=color)
        finally:
            self.setting_board = False

    def edited(self, *_):
        if self.setting_board or self.busy or self.session.original is None:
            return
        self.session.invalidate_solution()
        self.selector.configure(values=['Original photo', 'Rectified grid'])
        if self.view.get() == 'Solved photo':
            self.view.set('Original photo')
        self.status.configure(text='Givens edited — solve again to update the photo', fg=INK)
        self.detail.configure(text='Corrections are marked as an assisted result.')
        self.update_controls()
        self.render_photo()

    def confirm_faint_cells(self):
        if not self.session.review_cells:
            return True
        cells = ', '.join(f'R{r}C{c}' for r, c in self.session.review_cells)
        return messagebox.askyesno(
            'Check faint marks', f'Have you checked {cells} against the photograph?',
            parent=self.root
        )

    def solve_photo(self):
        if not self.confirm_faint_cells():
            return
        self.close_trace()
        board = self.get_board()
        self.run_job(lambda: self.session.solve_current(board, confirmed=True), self.solved,
                     'Solving with backtracking…', 'Checking the givens and looking for a unique solution.')

    def show_solution(self):
        if self.session.solution is None and not self.confirm_faint_cells():
            return
        self.close_trace()
        board = self.session.givens.copy() if self.session.solution is not None else self.get_board()
        self.run_job(lambda: self.session.solve_current(board, with_trace=True, confirmed=True), self.show_traced_solution,
                     'Recording the backtracking search…', 'The complete solution and its placement/backtrack trace will open together.')

    def show_traced_solution(self, solution):
        self.set_board(self.session.givens)
        self.view.set('Original photo')
        self.status.configure(text='Solving sequentially in the trace window…', fg=INK)
        self.detail.configure(text='Watch placements and backtracks. Finish jumps to the completed solution.')
        self.render_photo()
        self.trace_window = SolutionWindow(self.root, self.session.givens, self.session.trace,
                                           self.session.assisted, on_complete=lambda: self.solved(solution))

    def close_trace(self):
        if self.trace_window is not None:
            if self.trace_window.window.winfo_exists():
                self.trace_window.close()
            self.trace_window = None

    def solved(self, solution):
        self.set_board(solution, solution=True)
        self.selector.configure(values=['Original photo', 'Rectified grid', 'Solved photo'])
        self.view.set('Solved photo')
        count = int(np.count_nonzero(self.session.givens == 0))
        suffix = ' · assisted' if self.session.assisted else ''
        self.status.configure(text=f'Solved · {count} missing digits filled{suffix}', fg=GREEN)
        self.detail.configure(text='Unique solution found with backtracking. Save the full-resolution photo below.')
        self.board_text.configure(text='Completed grid · green digits were added')
        self.render_photo()

    def review_givens(self):
        self.close_trace()
        board = self.session.givens.copy()
        self.session.invalidate_solution()
        self.set_board(board)
        self.view.set('Original photo')
        self.selector.configure(values=['Original photo', 'Rectified grid'])
        self.status.configure(text='Review the givens, then solve again', fg=INK)
        self.detail.configure(text='Leave empty cells blank. Correct only digits read incorrectly.')
        self.board_text.configure(text=f'{np.count_nonzero(board)} givens · editable')
        self.update_controls()
        self.render_photo()

    def save_photo(self):
        default = self.session.path.stem + '_solved.png'
        path = filedialog.asksaveasfilename(title='Save solved photograph', initialfile=default,
                                           defaultextension='.png',
                                           filetypes=[('PNG image', '*.png'), ('JPEG image', '*.jpg')])
        if path:
            try:
                self.session.save(path)
            except (ValueError, OSError, cv.error) as exc:
                self.status.configure(text='Could not save the photo', fg='#ad403c')
                self.detail.configure(text=str(exc))
            else:
                self.status.configure(text='Solved photo saved', fg=GREEN)
                self.detail.configure(text=f'Saved {Path(path).name} at the original image resolution.')

    def run_job(self, work, success, title, detail):
        if self.busy:
            return
        self.busy = True
        self.status.configure(text=title, fg=INK)
        self.detail.configure(text=detail)
        self.progress.start(12)
        self.update_controls()
        self.future = self.executor.submit(work)
        self.root.after(70, lambda: self.poll(success))

    def poll(self, success):
        if not self.future.done():
            self.root.after(70, lambda: self.poll(success))
            return
        self.busy = False
        self.progress.stop()
        try:
            value = self.future.result()
        except Exception as exc:
            self.status.configure(text='This puzzle needs review', fg='#ad403c')
            self.detail.configure(text=str(exc))
            if self.session.original is None:
                self.board_text.configure(text='No grid read. Try a clearer, complete photo.')
        else:
            success(value)
        self.update_controls()

    def update_controls(self):
        has_photo = self.session.original is not None
        has_solution = self.session.solved_image is not None
        self.open_button.configure(state='disabled' if self.busy else 'normal')
        self.example_button.configure(state='disabled' if self.busy else 'normal')
        self.solve_button.configure(state='normal' if has_photo and not self.busy and not has_solution else 'disabled')
        self.trace_button.configure(state='normal' if has_photo and not self.busy else 'disabled')
        self.save_button.configure(state='normal' if has_solution and not self.busy else 'disabled')
        self.review_button.configure(state='normal' if has_solution and not self.busy else 'disabled')
        for row in self.cells:
            for entry in row:
                entry.configure(state='normal' if has_photo and not self.busy and not has_solution else 'disabled')

    def schedule_render(self, _event=None):
        if self.resize_job:
            self.root.after_cancel(self.resize_job)
        self.resize_job = self.root.after(100, self.render_photo)

    def render_photo(self):
        self.resize_job = None
        self.canvas.delete('all')
        w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
        if self.session.original is None:
            self.canvas.create_text(w/2, h/2-20, text='Your puzzle, solved in place.',
                                    font=('Segoe UI Semibold', 18), fill=MUTED)
            self.canvas.create_text(w/2, h/2+20, text='Open a Sudoku photo or try the sample.',
                                    font=('Segoe UI', 11), fill=MUTED)
            return
        image = self.session.original
        if self.view.get() == 'Solved photo' and self.session.solved_image is not None:
            image = self.session.solved_image
        elif self.view.get() == 'Rectified grid':
            image = self.session.result['rectified']
        pil = Image.fromarray(cv.cvtColor(image, cv.COLOR_BGR2RGB))
        pil.thumbnail((max(1, w-24), max(1, h-24)), Image.Resampling.LANCZOS)
        self.photo_ref = ImageTk.PhotoImage(pil)
        self.canvas.create_image(w/2, h/2, image=self.photo_ref)

    def close(self):
        self.close_trace()
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()


def main():
    if os.name == 'nt':
        # Configure only this process, so Windows display scaling does not make
        # the window larger than the screen or hide the solve/save controls.
        import ctypes
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except (AttributeError, OSError):
            pass
    try:
        root = tk.Tk()
    except tk.TclError:
        # Some packaged Python distributions expose Tcl files to Python while
        # Tcl's legacy file loader cannot open their WindowsApps installation.
        # Use a project-local copy of the same runtime's resources in that case.
        source = Path(sys.base_prefix) / 'tcl'
        local = ROOT / 'outputs' / 'tk_runtime'
        if not (source / 'tcl8.6' / 'init.tcl').is_file():
            raise
        for folder in ('tcl8.6', 'tk8.6'):
            shutil.copytree(source / folder, local / folder, dirs_exist_ok=True)
        os.environ['TCL_LIBRARY'] = str(local / 'tcl8.6')
        os.environ['TK_LIBRARY'] = str(local / 'tk8.6')
        root = tk.Tk()
    root.tk.call('tk', 'scaling', 1.25)
    SudokuApp(root)
    root.mainloop()


if __name__ == '__main__':
    main()
