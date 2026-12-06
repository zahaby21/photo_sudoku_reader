"""Completed solution plus interactive playback of actual backtracking events."""
import tkinter as tk
from tkinter import ttk
from .trace import TraceReplay


class SolutionWindow:
    def __init__(self, parent, givens, steps, assisted=False, on_complete=None):
        self.replay = TraceReplay(givens, steps)
        self.job = None
        self.updating = False
        self.on_complete = on_complete
        self.completed = False
        self.window = tk.Toplevel(parent)
        self.window.title('Show solution · Backtracking trace')
        self.window.geometry('720x760')
        self.window.minsize(660, 720)
        self.window.configure(bg='#f1f5f4')
        self.window.protocol('WM_DELETE_WINDOW', self.close)
        self.window.bind('<space>', lambda e: self.toggle())
        self.window.bind('<Left>', lambda e: self.move(-1))
        self.window.bind('<Right>', lambda e: self.move(1))
        self.window.bind('<Escape>', lambda e: self.close())
        self.heading = tk.Label(self.window, text='Solving sequentially with backtracking',
                                 font=('Segoe UI Semibold', 19), fg='#183d37', bg='#f1f5f4')
        self.heading.pack(pady=(16, 4))
        caption = 'Black = given · Green = placed · Orange = current step · Red = backtrack'
        if assisted:
            caption += '\nAssisted result: some givens were corrected before solving.'
        tk.Label(self.window, text=caption, bg='#f1f5f4', fg='#647771',
                 font=('Segoe UI', 9)).pack(pady=(0, 12))
        frame = tk.Frame(self.window, bg='#183d37', padx=2, pady=2)
        frame.pack()
        self.cells = []
        for r in range(9):
            row = []
            for c in range(9):
                label = tk.Label(frame, width=3, height=1, font=('Segoe UI Semibold', 18),
                                 bg='white', fg='#183d37', pady=3)
                label.grid(row=r, column=c, padx=(0, 3 if c in (2, 5) else 1),
                           pady=(0, 3 if r in (2, 5) else 1))
                row.append(label)
            self.cells.append(row)
        self.status = tk.Label(self.window, bg='#f1f5f4', fg='#183d37', font=('Segoe UI Semibold', 11))
        self.status.pack(pady=(12, 3))
        self.detail = tk.Label(self.window, bg='#f1f5f4', fg='#647771',
                               font=('Segoe UI', 10), wraplength=650, justify='center')
        self.detail.pack()
        controls = tk.Frame(self.window, bg='#f1f5f4')
        controls.pack(pady=(12, 5))
        self.buttons = []
        for text, command in [('Start', lambda: self.seek(0)),
                              ('Previous', lambda: self.move(-1)),
                              ('Play trace', self.toggle),
                              ('Next', lambda: self.move(1)),
                              ('Finish', lambda: self.seek(len(self.replay.steps)))]:
            button = ttk.Button(controls, text=text, command=command)
            button.pack(side='left', padx=3)
            self.buttons.append(button)
        self.speed = tk.StringVar(value='10×')
        ttk.Combobox(self.window, state='readonly', textvariable=self.speed,
                     values=['1×', '2×', '10×', '50×'], width=8).pack(pady=(2, 4))
        self.slider = tk.Scale(self.window, from_=0, to=max(1, len(steps)), orient='horizontal',
                               showvalue=False, command=self.slide, bg='#f1f5f4',
                               highlightthickness=0, length=620, resolution=1)
        self.slider.pack()
        self.log = tk.Text(self.window, height=4, width=75, wrap='word', relief='flat',
                            font=('Consolas', 9), bg='white', fg='#183d37', padx=10, pady=6)
        self.log.pack(fill='x', padx=24, pady=(6, 12))
        # Start with givens and animate the real row-by-row search automatically.
        self.render()
        self.window.lift()
        if steps:
            self.buttons[2].configure(text='Pause')
            self.job = self.window.after(350, self.tick)

    def describe(self, step):
        cell = f'row {step.row+1}, column {step.column+1}'
        if step.action == 'remove':
            return f'Backtrack: remove {step.digit} from {cell}; that branch led to a dead end.'
        allowed = ', '.join(map(str, step.candidates))
        return f'Place {step.digit} at {cell}. Allowed digits: {allowed}. Search depth: {step.depth+1}.'

    def render(self):
        state = self.replay
        last = state.steps[state.position-1] if state.position else None
        finished = state.position == len(state.steps)
        for r in range(9):
            for c in range(9):
                given = state.givens[r, c] != 0
                bg = '#edf1ef' if given else 'white'
                fg = '#183d37' if given else '#17834b'
                if last and not finished and (r, c) == (last.row, last.column):
                    bg = '#fbdcda' if last.action == 'remove' else '#ffebbe'
                self.cells[r][c].configure(text=str(state.board[r,c]) if state.board[r,c] else '', bg=bg, fg=fg)
        if finished:
            self.heading.configure(text='The complete solution')
            self.status.configure(text=f'Complete solution · {len(state.steps)} recorded search steps')
            self.detail.configure(text='Press Play trace to watch from the beginning, or use Previous to go backward.')
        else:
            self.heading.configure(text='Solving sequentially with backtracking')
            self.status.configure(text=f'Step {state.position} of {len(state.steps)}')
            self.detail.configure(text=self.describe(last) if last else 'Starting givens. Empty cells are filled left to right, top to bottom. A dead end triggers backtracking.')
        self.buttons[0].configure(state='normal' if state.position else 'disabled')
        self.buttons[1].configure(state='normal' if state.position else 'disabled')
        self.buttons[3].configure(state='disabled' if finished else 'normal')
        self.buttons[4].configure(state='disabled' if finished else 'normal')
        self.buttons[2].configure(state='normal' if state.steps else 'disabled')
        self.updating = True
        self.slider.set(state.position)
        self.updating = False
        lines = [f'{i+1}. {self.describe(state.steps[i])}' for i in range(max(0,state.position-4),state.position)]
        self.log.configure(state='normal')
        self.log.delete('1.0','end')
        self.log.insert('1.0','\n'.join(lines) or 'No search steps yet. Original givens stay fixed throughout the search.')
        self.log.configure(state='disabled')
        if finished and not self.completed:
            self.completed = True
            if self.on_complete:
                self.on_complete()

    def pause(self):
        if self.job is not None:
            self.window.after_cancel(self.job)
            self.job = None
        self.buttons[2].configure(text='Play trace')

    def seek(self, position):
        self.pause()
        self.replay.seek(position)
        self.render()
        return 'break'

    def move(self, offset):
        return self.seek(max(0,min(len(self.replay.steps),self.replay.position+offset)))

    def slide(self, value):
        if not self.updating and int(float(value)) != self.replay.position:
            self.seek(min(len(self.replay.steps),int(float(value))))

    def toggle(self):
        if self.job is not None:
            self.pause()
        elif self.replay.steps:
            if self.replay.position == len(self.replay.steps):
                self.replay.seek(0)
            self.buttons[2].configure(text='Pause')
            self.tick()
        return 'break'

    def tick(self):
        self.job = None
        if self.replay.position < len(self.replay.steps):
            self.replay.seek(self.replay.position+1)
            self.render()
        if self.replay.position < len(self.replay.steps):
            delay = {'1×':650, '2×':300, '10×':60, '50×':12}[self.speed.get()]
            self.job = self.window.after(delay,self.tick)
        else:
            self.buttons[2].configure(text='Play trace')

    def close(self):
        self.pause()
        if not self.completed and self.on_complete:
            self.completed = True
            self.on_complete()
        self.window.destroy()
