# MetExtract II

A comprehensive metabolite extraction and analysis tool for stable isotope labeled, untargeted metabolomics. 

## Installation

### Install uv
Please install uv. For instruction see [https://docs.astral.sh/uv/getting-started/installation/](https://docs.astral.sh/uv/getting-started/installation/).

### Install git
Please install git. For instructions use [https://git-scm.com/](https://git-scm.com/). 

### Clone MetExtract II
```bash
# Clone the repository
git clone https://github.com/chrboku/MetExtract-II
cd MetExtract-II
```

## Module selection
MetExtract consists of two modules, namely ```TracExtract``` and ```AllExtract```. TracExtract ist designed for finding metabolism products of endogenous or exogenous secondary metabolites that are not participating in the primary metabolism (e.g., glucose), while AllExtract is designed to find completely isotopically labeled metabolites from co-cultivation experiments. 

## Quick Start
```bash
uv run python -m src.MExtract --module MODULE
```

## Usage

### Running the Applications

```bash
# Main application (MExtract) - Primary metabolite extraction interface
uv run python -m src.MExtract --module MODULE

# MetExtract II Main Interface - Alternative main interface
uv run python -m src.MetExtractII_Main
```

### Run with Command Line Parameters

`src.MExtract` accepts the following command line parameters:

| Parameter | Short | Description | Default |
|-----------|-------|-------------|---------|
| `--module MODULE` | `-m` | Module to start: `TracExtract` or `AllExtract` | `TracExtract` |
| `--exit` | `-e` | Start the application and exit immediately (for GUI debugging) | off |
| `--help` | `-h` | Show the help message and exit | |

```bash
# Start AllExtract
uv run python -m src.MExtract --module AllExtract

# Start TracExtract (default module)
uv run python -m src.MExtract -m TracExtract

# Start the application and exit directly (GUI debugging)
uv run python -m src.MExtract -m TracExtract --exit
```

Note: Processing of group (`.grp`) files from the command line is currently not supported. Start the module as shown above and load the `.grp` file in the GUI (drag and drop it into the main window or use the menu to load a group file), then run all processing steps from the interface.


### Code Formatting
MetExtract uses the ruff code formatter that can be executed with the following commands.
```bash
# Format code with Black
uvx ruff format
```

# License
This project is licensed under the GNU GENERAL PUBLIC LICENSE (see LICENSE.txt for a full copy of the licensing conditions).