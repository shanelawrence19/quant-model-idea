#!/bin/bash
# Launch the Streamlit GUI

echo "Starting Trading Model GUI..."
echo "Opening http://localhost:8501 in your browser"
echo ""
echo "Press Ctrl+C to stop the server"

/bin/python3 -m streamlit run /home/shane/quant-model/app.py
