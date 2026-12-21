import pathlib
p = pathlib.Path('src/kfe/io/clip_render.py')
t = p.read_text(encoding='utf-8')
# Update to new S0.2 Candidate schema
t = t.replace('candidate.t_contact', 'candidate.t')
t = t.replace('candidate.t_peak', 'candidate.t')
t = t.replace('candidate.shot_id', 'candidate.video_id')
t = t.replace('candidate.match_id', 'candidate.video_id')
t = t.replace('candidate.technique', 'candidate.cls')
t = t.replace('candidate.limb', 'candidate.cls')
p.write_text(t, encoding='utf-8')