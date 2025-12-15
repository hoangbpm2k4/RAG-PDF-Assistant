from functools import lru_cache

from app.core.config import settings


@lru_cache(maxsize=1)
def get_llm():
    provider = settings.llm_provider.lower().strip()
    if provider == "openai":
        from langchain_openai import ChatOpenAI
        if not settings.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is required for LLM_PROVIDER=openai")
        return ChatOpenAI(model=settings.openai_model, api_key=settings.openai_api_key, temperature=0)
    if provider == "ollama":
        from langchain_community.chat_models import ChatOllama
        return ChatOllama(model=settings.ollama_model, base_url=settings.ollama_base_url, temperature=0)
    if provider == "huggingface" or provider == "hf":
        from langchain_huggingface import HuggingFacePipeline
        from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
        import torch

        # Login to HuggingFace if token is provided (for gated models)
        # Uncomment if using gated models like meta-llama/Llama-3.2-1B-Instruct
        # if settings.huggingface_api_key:
        #     from huggingface_hub import login
        #     login(token=settings.huggingface_api_key)
        #     print("✓ Logged in to HuggingFace")

        # Detect device
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading LLM on device: {device}")

        # Prepare token parameter for gated models
        token_param = settings.huggingface_api_key if settings.huggingface_api_key else None

        # Load model and tokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            settings.huggingface_model,
            token=token_param
        )
        model = AutoModelForCausalLM.from_pretrained(
            settings.huggingface_model,
            token=token_param,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
            device_map="auto" if device == "cuda" else None,
        )

        # Create pipeline with DETERMINISTIC mode by default (for legal accuracy)
        # Set HF_DO_SAMPLE=true in .env to enable sampling if needed
        pipe = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=1024,
            do_sample=settings.hf_do_sample,  # False = deterministic (greedy)
            temperature=settings.hf_temperature if settings.hf_do_sample else None,
            top_p=0.9 if settings.hf_do_sample else None,
            top_k=50 if settings.hf_do_sample else None,
            repetition_penalty=1.8,  # Prevent repetition
        )

        return HuggingFacePipeline(pipeline=pipe)
    raise ValueError(f"Unknown LLM_PROVIDER={settings.llm_provider}")
