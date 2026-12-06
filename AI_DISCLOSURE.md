# Use of AI tools

CSCE 4603 Fall 2026 course project, Photo Sudoku Reader.
Team: Ahmed Elzahaby, Ali Montasser, Farida Haytham.

In line with the course AI policy (Lecture 01), we disclose that AI assistants were used during
this project.

## Tools used

- **OpenAI Codex**, during development up to the checkpoint and the first full pipeline:
  implementation help, debugging, transcription of the given digits of puzzles 01-15, evaluation
  scripts, the desktop interface and a first draft of the report.
- **Anthropic Claude**, in the final phase: auditing the repository against the project
  handout; generating the printable puzzles 16-25 and their answer boards; help with
  implementing the grid-candidate check, the Fourier cell-size estimate and the curved-page
  method; the evaluation, notebook and figure scripts; and revising the report text.

## What the team did

- Chose the project option and the methods, within the course topics.
- Printed and photographed every puzzle in the dataset (no external images or datasets).
- Recorded the demo video and will give the live demonstration.
- Reviewed the code and the results, and is responsible for every part of the submission.
  Every team member can explain every stage of the pipeline.

## What was not used

- No pretrained model, OCR engine or external digit dataset: every classifier is trained here,
  on digits rendered with `cv2.putText` and on crops from our own training photos.
- No ready-made Sudoku detector or solver library.
- No AI-generated images. Every photo in the dataset is a real phone photograph taken by the team.
