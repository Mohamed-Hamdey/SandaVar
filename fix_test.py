# Save this as fix_test.py and run: python fix_test.py
import re
from pathlib import Path

test_file = Path('tests/unit/test_label_audit.py')
content = test_file.read_text(encoding='utf-8')

# Find and replace the entire test_pose_coverage_three_cases function
old_pattern = r'def test_pose_coverage_three_cases\(\) -> None:.*?assert cov\["no_pose"\] == 0'

new_test = '''def test_pose_coverage_three_cases() -> None:
    shots = [
        {"shot_id": "v_s001", "start_sec": "0.0", "end_sec": "4.0"},
        {"shot_id": "v_s002", "start_sec": "4.0", "end_sec": "6.0"}
    ]
    rows = [_row(25), _row(125), _row(500)]
    cov = pose_coverage(rows, shots, {"v_s001"})
    assert cov["ok"] == 1
    assert cov["no_pose"] == 1
    assert cov["no_shot"] == 1'''

content_new = re.sub(old_pattern, new_test, content, flags=re.DOTALL)

if content_new == content:
    print("ERROR: Pattern not found! Trying alternative approach...")
    # Find the function and replace it completely
    lines = content.split('\n')
    start_idx = None
    end_idx = None
    
    for i, line in enumerate(lines):
        if 'def test_pose_coverage_three_cases' in line:
            start_idx = i
        elif start_idx is not None and line.strip().startswith('def ') and i > start_idx:
            end_idx = i
            break
    
    if start_idx is not None:
        if end_idx is None:
            end_idx = len(lines)
        
        # Replace the function
        new_lines = lines[:start_idx] + new_test.split('\n') + [''] + lines[end_idx:]
        content_new = '\n'.join(new_lines)
        print(f"Replaced lines {start_idx} to {end_idx}")

test_file.write_text(content_new, encoding='utf-8')
print("✅ Fixed test_pose_coverage_three_cases")
print("\nVerifying the change:")
print("-" * 60)
for line in content_new.split('\n')[start_idx:start_idx+15]:
    print(line)
print("-" * 60)