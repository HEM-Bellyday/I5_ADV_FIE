# KaRean • Khmer Spark-TTS V3
Open Docker Desktop. In Terminal run `cd ~/Downloads/KhmerTTS && bash start.sh` after unzipping. Keep Terminal open. The script checks models/ and then Google Drive for desktop on macOS. Allow Docker read access if prompted. If Drive streaming fails, download these files locally into the project, preserving names and extracting any ZIP folders.

- models/Spark_TTS_2000_v3/final_adapter/adapter_config.json
- models/Spark_TTS_2000_v3/final_adapter/adapter_model.safetensors
- models/Spark_TTS_2000_v1/prepared_pairs.jsonl

A custom parent folder also works with `MODEL_ROOT="/path/to/parent" bash start.sh`. Use a complete matching V3 adapter. No training or GPU required. The V1 file supplies only voice conditioning. This build chooses the first record with 32 global tokens, so the voice may differ from the notebook's shuffled training reference. Use only authorized voice data.

First startup needs internet for the image, Spark code and unsloth/Spark-TTS-0.5B with BiCodec. Allow several GB of disk and memory. The base is cached in a named volume. The app binds only to localhost. After "Application startup complete" open http://localhost:8080 and test a short Khmer sentence. CPU generation may be slow. A natural stop does not guarantee all words were spoken. Check the audio.

Check http://localhost:8080/health or http://localhost:8080/docs. Example from another terminal

    curl -f http://localhost:8080/tts -H 'Content-Type: application/json' -d '{"text":"សួស្តី"}' -o sample.wav

Ctrl+C stops the services. Run the same start command next time. If startup fails check the terminal for missing files, network errors or memory limits. This package has not been tested with live weights or Docker.
