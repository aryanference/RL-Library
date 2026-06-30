import os
import glob
import shutil

def mass_rename(root_dir):
    # 1. Rename src/ludic to src/tracerl
    old_dir = os.path.join(root_dir, 'src', 'ludic')
    new_dir = os.path.join(root_dir, 'src', 'tracerl')
    if os.path.exists(old_dir):
        os.rename(old_dir, new_dir)
        print(f"Renamed {old_dir} to {new_dir}")
    
    # 2. Find all text files (.py, .md, .toml)
    extensions = ['*.py', '*.md', '*.toml']
    files_to_process = []
    
    for ext in extensions:
        # We use rglob equivalent
        for root, dirs, files in os.walk(root_dir):
            if '.git' in root or '.venv' in root or '__pycache__' in root:
                continue
            for file in files:
                if file.endswith(ext.replace('*', '')):
                    files_to_process.append(os.path.join(root, file))
                    
    print(f"Found {len(files_to_process)} files to process.")
    
    # 3. Search and replace
    for filepath in files_to_process:
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                content = f.read()
            
            new_content = content
            # Replacements
            new_content = new_content.replace('from tracerl', 'from tracerl')
            new_content = new_content.replace('import tracerl', 'import tracerl')
            new_content = new_content.replace('tracerl.', 'tracerl.')
            new_content = new_content.replace('TraceRLEnv', 'TraceRLEnv')
            
            if filepath.endswith('pyproject.toml'):
                new_content = new_content.replace('name = "ludic"', 'name = "tracerl"')
            
            if filepath.endswith('.md'):
                new_content = new_content.replace('Ludic', 'TraceRL')
                new_content = new_content.replace('ludic', 'tracerl')
                
            if content != new_content:
                with open(filepath, 'w', encoding='utf-8') as f:
                    f.write(new_content)
                print(f"Updated {filepath}")
        except Exception as e:
            print(f"Failed to process {filepath}: {e}")

if __name__ == '__main__':
    mass_rename('.')
