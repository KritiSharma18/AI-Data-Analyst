# AI Data Analyst Agent

Upload any CSV or Excel file to get automated EDA and trends, and ask questions 
about it in plain English, no SQL or code required.

## Live Demo
🔗 [Try it here](https://analytllm.streamlit.app)

![App Screenshot](screenshot.png)

## Features
- Automated EDA: column types, missing values, duplicates, summary statistics and correlations
- Trend detection over daily or monthly data, with charts
- Natural language questions answered by an LLM agent that calls Pandas tools
- Calculations run on the full dataset
- Shows how each answer was calculated
- Supports CSV and Excel formats

## Tech Stack
Python · Streamlit · Pandas · Groq API · GPT-OSS 120B

## Run Locally
Add your key to `.streamlit/secrets.toml`:
```toml
GROQ_API_KEY = "your_key_here"
```
Then run:
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Example Questions
- *"What is the average age in this dataset?"*
- *"Which column has the most missing values?"*
- *"How many rows have sales greater than 1000?"*

## Limitations
- Questions are limited to what the built-in tools can compute
- Ambiguous date formats (day/month order) may be read wrongly
- Column names and tool results are sent to the Groq API

## Future Improvements
- [ ] Auto-generate charts from query results
- [ ] SQL-style query support
- [ ] Multi-file analysis
- [ ] Export answers to PDF
