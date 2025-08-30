#!/usr/bin/env python3

def get_basic_moa_configurations():
 
    # Standard aggregator system prompt from the original MoA paper
    AGGREGATOR_SYSTEM_PROMPT = """You have been provided with a set of responses from various open-source models to the latest user query. Your task is to synthesize these responses into a single, high-quality response. It is crucial to critically evaluate the information provided in these responses, recognizing that some of it may be biased or incorrect. Your response should not simply replicate the given answers but should offer a refined, accurate, and comprehensive reply to the instruction. Ensure your response is well-structured, coherent, and adheres to the highest standards of accuracy and reliability.

Responses from models:"""

    # Reference models from the original paper
    REFERENCE_MODELS = [
        "meta-llama/Llama-3.3-70B-Instruct-Turbo",
        "Qwen/Qwen2.5-72B-Instruct-Turbo", 
        "Qwen/Qwen2.5-Coder-32B-Instruct",
        "deepseek-ai/DeepSeek-V3"
    ]
    
    # Aggregator model
    AGGREGATOR_MODEL = "deepseek-ai/DeepSeek-V3"
    
    return {
        # Add to the return dictionary in get_basic_moa_configurations():
        "traditional_moa_optimized": {
            "type": "traditional_moa",
            "name": "Traditional MoA (Optimized)",
            "reference_models": [
                "Qwen/Qwen2.5-72B-Instruct-Turbo",         # → qwen2.5:14b
                "meta-llama/Llama-3.3-70B-Instruct-Turbo", # → llama3.1:8b
                "mistralai/Mixtral-8x7B-Instruct-v0.1",    # → mistral:7b
                "microsoft/WizardLM-2-8x22B",              # → wizardlm2:7b
                "Qwen/Qwen2.5-7B-Instruct-Turbo",          # → qwen2.5:7b
                "Qwen/Qwen2.5-Coder-32B-Instruct"          # → deepseek-coder:6.7b
            ],
            "aggregator_model": "deepseek-ai/DeepSeek-V3",  # → qwen2.5:14b
            "aggregator_system_prompt": AGGREGATOR_SYSTEM_PROMPT,
            "layers": 3,
            "temperature": 0.7,
            "max_tokens": 512,
            "ollama_base_url": "http://localhost:11434" 
        },

        "self_moa_optimized": {
            "type": "self_moa",
            "name": "Self-MoA (Optimized)",
            "proposer_model":   "Qwen/Qwen2.5-72B-Instruct-Turbo",    # → qwen2.5:14b
            "aggregator_model": "deepseek-ai/DeepSeek-V3",                 # → qwen2.5:14b
            "aggregator_system_prompt": AGGREGATOR_SYSTEM_PROMPT,
            "num_proposers": 4,
            "layers": 2,
            "temperature": 0.7,
            "max_tokens": 512,
            "ollama_base_url": "http://localhost:11434"
        },
        
        # Quick test configurations for development
        "traditional_moa_quick": {
            "type": "traditional_moa",
            "name": "Traditional MoA (Quick Test)",
            "reference_models": REFERENCE_MODELS[:2],  # Only 2 models for speed
            "aggregator_model": AGGREGATOR_MODEL,
            "aggregator_system_prompt": AGGREGATOR_SYSTEM_PROMPT,
            "layers": 2,  # Fewer layers
            "temperature": 0.7,
            "max_tokens": 256,
            "ollama_base_url": "http://localhost:11434"
        },
        
        "self_moa_quick": {
            "type": "self_moa",
            "name": "Self-MoA (Quick Test)",
            "proposer_model": "meta-llama/Llama-3.3-70B-Instruct-Turbo",
            "aggregator_model": AGGREGATOR_MODEL,
            "aggregator_system_prompt": AGGREGATOR_SYSTEM_PROMPT,
            "num_proposers": 2,  # Fewer proposers
            "layers": 1,  # Single layer
            "temperature": 0.7,
            "max_tokens": 256,
            "ollama_base_url": "http://localhost:11434"
        }
    }

def get_provider_configs():
  
    return {
        "ollama": {
            "base_url": "http://localhost:11434",
            "timeout": 300,
            "cost_per_token": 0.0  # Free!
        },
        "together": {
            "api_key_env": "TOGETHER_API_KEY", 
            "base_url": "https://api.together.xyz/v1",
            "cost_per_token": 0.0008  # Approximate
        }
    }

def print_config_summary():
    """Print a summary of available configurations"""
    configs = get_basic_moa_configurations()
    
    print("🔧 Available MoA Configurations:")
    print("="*50)
    
    for key, config in configs.items():
        print(f"\n📋 {config['name']}")
        print(f"   Type: {config['type']}")
        if config['type'] == 'traditional_moa':
            print(f"   Reference Models: {len(config['reference_models'])}")
            print(f"   Layers: {config['layers']}")
        else:  # self_moa
            print(f"   Proposers: {config['num_proposers']}")
            print(f"   Layers: {config['layers']}")
        print(f"   Max Tokens: {config['max_tokens']}")
        
if __name__ == "__main__":
    print_config_summary()
