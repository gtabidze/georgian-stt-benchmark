import json, torch, soundfile as sf
from transformers import WhisperProcessor, WhisperForConditionalGeneration
man=[json.loads(l) for l in open('data/fleurs_ka_ge/manifest.jsonl')]
for name in ['openai/whisper-large-v3-turbo','openai/whisper-large-v3']:
    proc=WhisperProcessor.from_pretrained(name)
    m=WhisperForConditionalGeneration.from_pretrained(name, dtype=torch.float32).eval()
    tok=proc.tokenizer
    print(name, 'ka id', tok.convert_tokens_to_ids('<|ka|>'), 'sot', tok.convert_tokens_to_ids('<|startoftranscript|>'), 'gen lang_to_id ka', m.generation_config.lang_to_id.get('<|ka|>'))
    for it in man[:3]:
        a,sr=sf.read(it['rel_path'], dtype='float32')
        f=proc(a, sampling_rate=16000, return_tensors='pt').input_features
        with torch.no_grad():
            enc=m.get_encoder()(f).last_hidden_state
            dec_in=torch.tensor([[m.generation_config.decoder_start_token_id]])
            logits=m(encoder_outputs=(enc,), decoder_input_ids=dec_in).logits[0,-1]
        lang_ids=sorted(m.generation_config.lang_to_id.values())
        probs=torch.softmax(logits[lang_ids].float(), -1)
        top=torch.topk(probs,3)
        langs=[(tok.convert_ids_to_tokens(lang_ids[i]), round(float(p),3)) for p,i in zip(top.values, top.indices)]
        print('  detected', it['id'], langs, flush=True)
        for lang in ['ka','en']:
            with torch.no_grad():
                out=m.generate(f, language=lang, task='transcribe', num_beams=1, do_sample=False, max_new_tokens=80)
            print('   forced', lang, repr(proc.batch_decode(out, skip_special_tokens=True)[0][:150]), flush=True)
