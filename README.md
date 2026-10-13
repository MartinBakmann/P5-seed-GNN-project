# P5-seed-GNN-project

To install required modules/libs run the following terminal command: `pip install -r requirements.txt`

## How to run

To run the program, you need to run the files as modules, rather than a normal program. If you are running this using the VSCode launch options .json file, this is already done, and you do not need to deal with it.

If you want to run this in the console, you need to pass the `-m`-flag to the command, and when running a file use full-stops in place of slashes, and no file type hint. Additionally, you need to run it in the subfolder `gcn_seed_project`.

Example:

```bash
D:\GitProjects\P5-seed-GNN-project\gcn_seed_project>python -m scripts.create_figures
```

... Where the command being run is `python -m scripts.create_figures`

For Mac users, you need to run the `python3` command, as opposed to just `python`.

## Git guide

TODO

## Coding styleguide

This is a baseline coding standard for the project. Subject to change upon review from group.

- Indents: 4 spaces for each indentation level. Do not use tabs.
- Line length: Aim to keep lines readable. If a line becomes long because of a function call or expression, wrap it across multiple lines.
- Class names: Use PascalCase. Example: `GraphModel`, `DatasetLoader`, `TrainingPipeline`.
- Function names: Use snake_case. Example: `load_data`, `train_model`, `compute_accuracy`.
- Function style:
  - Function length: If a function becomes very large, split it into smaller parts... SOLID :3
  - Arguments: If a function takes a lot of arguments, either; Split it up into smaller functions, or make linebreaks in the formal parameters, of the function definition?
- Variable names: Use snake_case for regular variables and lowercase single-word names when appropriate. Use descriptive names that explain purpose, not just type. Example: `train_loader`, `hidden_dim`, `num_epochs`.
- Constants: Use UPPER_SNAKE_CASE for constants. Example: `LEARNING_RATE`, `DEFAULT_BATCH_SIZE`. All constants should be added to the `config.py` file
- Private/internal names: Prefix internal variables and helper methods with a single underscore when they are not intended to be part of the public API. Example: `_prepare_inputs`, `_cache_results`.
- File names: Use lowercase snake_case. Example: `data_loader.py`, `train_model.py`, `model_utils.py`.
  - Keep one (maybe two) functions in one file (one *functional unit* per file (separation of concerns)). This is to avoid merge conflicts. A multitude of (organised) files is preferable to merge conflicts. If the file-tree becomes too confusing, take it up with the group so we can refactor/organise folders as a group.
  - Be *extremely* careful if you change the format of the output of an API function, exposed to some other parts of the program.
- Imports: Keep imports at the top of each file, preferably grouped logically (standard library, third-party, local project modules). Remove unused imports before comitting anything.
- Boolean names: Prefer names that read like a condition, such as `is_trained`, `has_valid_data`, `use_dropout`.
- Docstrings: Docstrings are optional. Add them if it feels appropriate.
- Comments: Make comments inside the code only where they add actual value. Do not write comments that simply restate the code. Preferably explain *why* something is done, or the logic-flow of a non-obvious section.
- TODOs and placeholders: If something is intentionally unfinished, mark it clearly with a TODO comment and a short explanation. Example: `# TODO: replace placeholder with real validation metric once dataset is finalized.` Remember to periodically review the ongoing TODOs. If you want to "reserve" a TODO, annotate it somehow.
- Error handling: Prefer clear, explicit validation and exceptions over silent fallbacks. If an error can happen due to invalid input or missing data, handle it deliberately and clearly. If it becomes nesesary for clarity, expand the `Exception` class, but do not waste time on it if not nessesary.
- Avoid magic numbers: DO NOT use random magic numbers. If you pass a variable to a function, whose purpose is not readily apparent, wrap it in a variable for clarity.
