"""Build a short demo from actual automatic pipeline runs and record exact-board checks."""
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2 as cv
import joblib
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pypdfium2 as pdfium

from sudoku.checkpoint import read_photo, write_image
from sudoku.pipeline import read_board
from sudoku.solver import solve
from sudoku.vision import overlay
from tools.train_evaluate import load_boards

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / 'build'
SIZE = 1280, 720
FPS = 12
INK, GREEN, PALE = '#162d32', '#17724f', '#eef2ef'


def font(size, bold=False):
    try:
        return ImageFont.truetype('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf', size)
    except OSError:
        return ImageFont.load_default(size)


def title_frame(kicker, title, subtitle):
    frame = Image.new('RGB', SIZE, PALE)
    draw = ImageDraw.Draw(frame)
    draw.rectangle((0, 0, SIZE[0], 176), fill=INK)
    draw.text((52, 30), kicker, font=font(21, True), fill='#93d7b1')
    draw.text((52, 65), title, font=font(46, True), fill='white')
    draw.text((52, 132), subtitle, font=font(23), fill='white')
    return frame


def slide_text(frame, lines):
    draw = ImageDraw.Draw(frame)
    for i, line in enumerate(lines):
        draw.text((52, 215 + i*66), line, font=font(32, i == 0), fill=INK)


def show_panel(frame, image, label, x):
    draw = ImageDraw.Draw(frame)
    draw.rounded_rectangle((x, 200, x+548, 616), radius=12, fill='white')
    draw.text((x+18, 211), label, font=font(22, True), fill=INK)
    photo = Image.fromarray(cv.cvtColor(image, cv.COLOR_BGR2RGB))
    photo.thumbnail((522, 358))
    frame.paste(photo, (x+(548-photo.width)//2, 248+(358-photo.height)//2))


def write_scene(writer, frame, seconds):
    pixels = cv.cvtColor(np.asarray(frame), cv.COLOR_RGB2BGR)
    for _ in range(round(FPS * seconds)):
        writer.write(pixels)


def demo_record(image, truth, model):
    start = time.perf_counter()
    result = read_board(image, model)
    solved = result['solution'] is not None
    exact = bool(np.array_equal(result['board'], truth))
    correct_solution = solved and bool(np.array_equal(result['solution'], solve(truth)))
    rendered = overlay(image, result['result'], result['board'], result['solution']) if solved else None
    record = {'geometry': result['mode'], 'exact_board': exact, 'correct_solution': correct_solution,
              'assisted': False, 'status': 'solved' if solved else 'review_required',
              'seconds': round(time.perf_counter()-start, 3), 'error': result['error']}
    return result, rendered, record


def run():
    BUILD.mkdir(exist_ok=True)
    pdf = pdfium.PdfDocument(ROOT / 'output/pdf/puzzles_16_25_to_print.pdf')
    catalogue = json.loads((ROOT / 'output/pdf/boards_16_25.json').read_text())
    real_boards = load_boards()
    bundle = joblib.load(ROOT / 'artifacts/models.joblib')
    selected = bundle['selected']
    model = bundle['models'][selected]
    runs = {}
    rendered_pages = []
    for number in range(21, 26):
        name = f'puzzle_{number}'
        bitmap = pdf[number-16].render(scale=1.6).to_pil().convert('RGB')
        image = cv.cvtColor(np.asarray(bitmap), cv.COLOR_RGB2BGR)
        truth = np.array([[int(digit) for digit in row] for row in catalogue[name]])
        result, rendered, record = demo_record(image, truth, model)
        rendered_pages.append((name, image, result, rendered, record))
        runs[name] = {'input': 'digitally rendered print page', **record}
    pdf.close()
    examples = []
    for filename, title, subtitle in (
        ('puzzle_17_straight.jpg', 'Read a printed puzzle',
         'Team phone photo from the held-out puzzle split'),
        ('puzzle_16_angle.jpg', 'Read an angled page',
         'Team phone photo with perspective distortion'),
        ('puzzle_17_curved.jpg', 'Read a curved page',
         'Held-out photo; shared corners and cell-by-cell homographies'),
    ):
        image = read_photo(ROOT / 'dataset/raw' / filename)
        result, rendered, record = demo_record(image, real_boards[filename[:9]], model)
        runs[filename] = {'input': 'team phone photo', **record}
        examples.append((title, subtitle, image, result, rendered, record))
    fresh = next((item for item in rendered_pages if item[-1]['exact_board'] and item[-1]['correct_solution']), rendered_pages[0])
    name, image, result, rendered, record = fresh
    input_name = f'demo_input_{name}.png'
    write_image(BUILD / input_name, image)
    examples.append(('Run on a new Sudoku', f'{name.replace("_", " ").capitalize()} rendered from the team print PDF',
                     image, result, rendered, record))
    writer = cv.VideoWriter(str(BUILD / 'demo.mp4'), cv.VideoWriter_fourcc(*'mp4v'), FPS, SIZE)
    if not writer.isOpened():
        raise OSError('Could not open the demo video writer.')
    durations = []
    try:
        intro = title_frame('CSCE 4603  /  OPTION 1', 'Photo Sudoku Reader',
                            'Ahmed Elzahaby, Ali Montasser, Farida Haytham')
        slide_text(intro, ['From an input image to a solved grid',
                                'Locate the grid and rectify the cells',
                                'Read the givens and solve by backtracking',
                                'Project missing digits back onto the input'])
        write_scene(writer, intro, 6)
        durations.append(6)
        for i,(title,subtitle,image,result,rendered,record) in enumerate(examples, 1):
            frame = title_frame(f'INPUT {i}  /  {len(examples)}', title, subtitle)
            show_panel(frame, image, 'Original input', 54)
            if result['result'] is not None:
                show_panel(frame, result['result']['rectified'], f"900 x 900 grid  /  {record['geometry']}", 678)
            ImageDraw.Draw(frame).text((54,642), 'Read and rectify the grid before recognizing the givens.',
                                       font=font(23), fill=INK)
            write_scene(writer, frame, 8)
            durations.append(8)
            frame = title_frame(f'OUTPUT {i}  /  {len(examples)}', title, subtitle)
            show_panel(frame, image, 'Original input', 54)
            if rendered is not None:
                show_panel(frame, rendered, 'Automatic solution overlay', 678)
            verified = record['exact_board'] and record['correct_solution']
            status = 'Exact givens and correct solution' if verified else 'Review required or reference mismatch'
            ImageDraw.Draw(frame).text((54,642), f"{status}  |  {record['seconds']:.2f} s  |  No assistance",
                                       font=font(24, True), fill=GREEN if verified else INK)
            write_scene(writer, frame, 11)
            durations.append(11)
        rendered_correct = sum(r['exact_board'] and r['correct_solution']
                               for r in runs.values() if r['input']=='digitally rendered print page')
        end = title_frame('RESULTS', 'New input and evaluation',
                          'The rendered print pages are separate from the phone-photo evaluation.')
        slide_text(end, [f'Rendered pages: {rendered_correct}/5 read and solved exactly',
                               'The dataset metrics use all 45 team phone photos.',
                               'The report breaks out paper, screen, and lighting conditions.'])
        write_scene(writer, end, 7)
        durations.append(7)
    finally:
        writer.release()
    summary = {'model':selected, 'model_sha256':__import__('hashlib').sha256((ROOT/'artifacts/models.joblib').read_bytes()).hexdigest(), 'seconds':sum(durations), 'featured_new_input':input_name,
               'new_renders_solved':rendered_correct, 'new_renders_total':5, 'runs':runs}
    (ROOT / 'artifacts/demo_checks.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    run()

