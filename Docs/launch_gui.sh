#!/bin/bash
# Triton Pipeline Builder - Launch Scripts (Linux/macOS)

echo "============================================================"
echo "         Triton Pipeline Builder"
echo "============================================================"
echo ""

# Check if Python is installed
if ! command -v python3 &> /dev/null; then
    echo "Error: Python 3 is not installed"
    echo ""
    echo "Please install Python 3.8+ first:"
    echo "  macOS: brew install python3"
    echo "  Ubuntu/Debian: sudo apt-get install python3 python3-tk"
    echo "  Fedora: sudo dnf install python3 python3-tkinter"
    exit 1
fi

# Check if tkinter is available
python3 -c "import tkinter" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "Error: tkinter is not installed"
    echo ""
    echo "Please install tkinter:"
    echo "  macOS: brew install python-tk@3.11  (or appropriate version)"
    echo "  Ubuntu/Debian: sudo apt-get install python3-tk"
    echo "  Fedora: sudo dnf install python3-tkinter"
    exit 1
fi

# Check if pipeline_builder.py exists
if [ ! -f "pipeline_builder.py" ]; then
    echo "Error: pipeline_builder.py not found in current directory"
    echo ""
    echo "Please run this script from the directory containing pipeline_builder.py"
    exit 1
fi

echo "Starting Pipeline Builder GUI..."
echo ""

# Launch GUI
python3 pipeline_builder.py

echo ""
echo "Pipeline Builder closed."
