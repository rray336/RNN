from flask import Flask, render_template_string, send_from_directory
import os

app = Flask(__name__)

OUTPUT_FILES = [
    'out-input.txt',
    'smp-input.txt',
    'input.txt',
    # Add more output files here if needed
]

@app.route('/')
def index():
    files = [f for f in OUTPUT_FILES if os.path.exists(f)]
    return render_template_string('''
    <h1>RNN Generated Output Files</h1>
    <ul>
    {% for file in files %}
      <li><a href="/view/{{ file }}">{{ file }}</a></li>
    {% endfor %}
    </ul>
    ''', files=files)

@app.route('/view/<filename>')
def view_file(filename):
    if filename not in OUTPUT_FILES or not os.path.exists(filename):
        return "File not found", 404
    with open(filename, 'r', encoding='utf-8', errors='replace') as f:
        content = f.read()
    return render_template_string('''
    <h2>{{ filename }}</h2>
    <pre style="white-space: pre-wrap; word-break: break-all; background: #f4f4f4; padding: 1em;">{{ content }}</pre>
    <a href="/">Back to file list</a>
    ''', filename=filename, content=content)

if __name__ == '__main__':
    app.run(debug=True)
