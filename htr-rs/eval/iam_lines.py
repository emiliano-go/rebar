#!/usr/bin/env python3
"""Export IAM line images to PNG + a JSONL manifest for the HTR evaluator."""
import io, json, os, sys
import pyarrow.parquet as pq
from PIL import Image

limit = int(sys.argv[1]) if len(sys.argv) > 1 else 300
out = sys.argv[2] if len(sys.argv) > 2 else 'iam_lines'
source = os.environ.get('REBAR_IAM_PARQUET', 'iam/test.parquet')
table = pq.read_table(source).slice(0, limit).to_pylist()
os.makedirs(out, exist_ok=True)
with open(os.path.join(out, 'manifest.jsonl'), 'w') as fh:
    for i, row in enumerate(table):
        img = Image.open(io.BytesIO(row['image']['bytes'])).convert('L')
        name = f'iam_{i:05d}.png'
        img.save(os.path.join(out, name))
        fh.write(json.dumps({'image': os.path.join(out, name), 'gold': row['text']}) + '\n')
print(f'wrote {len(table)} lines to {out}')
