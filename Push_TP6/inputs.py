import re,json
from pathlib import Path

def locate(root=Path('/models')):
    adapter=root/'Spark_TTS_2000_v3'/'final_adapter'
    for name in ['adapter_config.json','adapter_model.safetensors']:
        f=adapter/name
        if not f.is_file() or not f.stat().st_size:
            raise FileNotFoundError(f'Missing {f}. Download the full final_adapter folder from Drive.')
    if json.loads((adapter/'adapter_config.json').read_text())['peft_type']!='LORA':
        raise ValueError('Expected a LoRA adapter')
    cache=root/'Spark_TTS_2000_v1'/'prepared_pairs.jsonl'
    with cache.open(encoding='utf8') as stream:
        for line in stream:
            try: row=json.loads(line)
            except ValueError: continue
            tokens=re.findall(r'<\|bicodec_global_\d+\|>',row.get('text',''))
            if len(tokens)==32:
                return adapter,{'text':''.join(tokens)}
    raise ValueError('No reference with 32 global tokens found')
if __name__=='__main__':
    print('Found V3 adapter files and voice reference',locate()[0])
