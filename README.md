# 🤖 Interface gradio avec Mistral-3-3B-Instruct-2512 sur vLLM - GPU de 12Go

Une interface utilisateur pour interagir avec le modèle [Mistral-3-3B-Instruct-2512](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512 "Ministral-3-3B-Instruct-2512") via vLLM, avec support des images et paramétrage de la température.

## 📸 Illustration

![Interface vLLM](default.png)

## 🔧 Installation

### Prérequis
- [vLMM](https://github.com/vllm-project/vllm "vLLM")
- [Gradio](https://github.com/gradio-app/gradio "Gradio")

### Étapes d'installation

1. **Cloner le dépôt** :
    ```bash
    git clone https://github.com//ycFreddy/vLLM-interface.git
    cd vllm-interface
    ```
2. **Installer les dépendances** :
    ```bash
    pip install -r requirements.txt
    ```
  
 ### Lancer l'interfcae

1. **Lancer vLLM** :
    ```bash
    vllm serve mistralai/Ministral-3-3B-Instruct-2512 --tokenizer_mode mistral --config_format mistral --load_format mistral --enable-auto-tool-choice --tool-call-parser mistral --gpu-memory-utilization 0.85 --max-model-len 32768
    ```
2. **Lancer l'interface** :
    ```bash
    python vLLM-interface.py
    ```