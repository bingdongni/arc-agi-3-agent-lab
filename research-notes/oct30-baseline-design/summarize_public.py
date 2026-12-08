import json
from pathlib import Path
root=Path(r'D:\Kaggle\arc3-research-20261030\public')
for p in sorted(root.glob('*/*.ipynb')):
    nb=json.loads(p.read_text(encoding='utf-8'))
    print('\n===',p.parent.name,p.name,'cells',len(nb.get('cells',[])),'===')
    print('metadata keys', list(nb.get('metadata',{}).keys()))
    for i,c in enumerate(nb.get('cells',[])):
        if c.get('cell_type')!='code': continue
        s=''.join(c.get('source',[]))
        low=s.lower()
        if any(k in low for k in ['model_sources','qwen','vllm','sglang','benchmark','n_passes','games =','priority','scheduler','system prompt','world model','memory','action(']):
            lines=[line.strip() for line in s.splitlines() if line.strip()]
            print(f'-- cell {i} chars={len(s)}')
            for line in lines[:30]:
                if any(k in line.lower() for k in ['model','benchmark','n_passes','games','priority','scheduler','memory','world model','action','vllm','sglang','qwen','system prompt','context']):
                    print(line[:240])
