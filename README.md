# MoA TTFT Optimization System

A comprehensive research-grade evaluation system implementing Mixture-of-Agents (MoA) with Time-to-First-Token (TTFT) optimizations, supporting multiple providers and benchmarks.



1. **Python Environment**:
```bash
pip install -r requirements.txt
```

2. **Provider Setup**:

For **Ollama** (recommended for local evaluation):
```bash
# Install Ollama
curl -fsSL https://ollama.ai/install.sh | sh

# Pull required models
ollama pull qwen2.5:14b
ollama pull llama3.1:8b
ollama pull mistral:7b
ollama pull qwen2.5:7b
ollama pull wizardlm2:7b
ollama pull deepseek-coder:6.7b

# Start Ollama server
ollama serve
```

For **Together AI**:
```bash
export TOGETHER_API_KEY="your_api_key_here"
```

## Running TTFT Optimization System

### Main TTFT System (Primary File)

**`fixed_enhanced_moa_systemv1.py`** - This is the main file for running the TTFT system with all optimizations.

**With Ollama** (local, free):
```bash
# Run the main TTFT optimization system
python fixed_enhanced_moa_systemv1.py

# When prompted, select: ollama
```

**With Together AI** (cloud, paid):
```bash
# Set API key first
export TOGETHER_API_KEY="your_key"

# Run the main system
python fixed_enhanced_moa_systemv1.py

# When prompted, select: together
```

This will run all optimizations:
- `baseline` - Standard 3-layer MoA
- `smart_query_routing` - Query complexity-based model selection  
- `streaming_incremental_aggregation` - Streaming responses with early termination
- `enhanced_caching` - Semantic caching system
- `streaming_semantic_dedup` - Real-time duplicate filtering


## Running Benchmarks

### 1. AlpacaEval (Research Standard)

**Basic AlpacaEval with Enhanced TTFT**:
```bash
# Ollama (5 examples for testing)
python latest_research_grade_alpacaeval_enhanced.py --test ollama --examples 5

# Together AI (full evaluation)
python latest_research_grade_alpacaeval_enhanced.py --test together 

# Specific optimizations only
python latest_research_grade_alpacaeval_enhanced.py --test ollama --optimizations baseline enhanced_caching streaming_semantic_dedup
```


### 2. MT-Bench (Multi-turn Conversations)

**Basic MT-Bench**:
```bash
# Ollama with sample questions
python mt_bench_ttft_complete.py --test ollama --judge ollama --max-examples 10

# Together AI with full evaluation
python mt_bench_ttft_complete.py --test together --judge together --max-examples 50

# Specific optimizations
python mt_bench_ttft_complete.py --test ollama --optimizations baseline incremental_aggregation caching

# Specific categories only
python mt_bench_ttft_complete.py --test ollama --categories Writing Coding Math

```

### 3. Arena-Hard (Competitive Benchmark)

**Basic Arena-Hard**:
```bash
# Ollama evaluation
python latest_arena_hard_enhanced_ttft.py --test ollama --judge ollama --max-examples 10

# Together AI evaluation
python latest_arena_hard_enhanced_ttft.py --test together --judge together --max-examples 50

# Full research-grade evaluation
python latest_arena_hard_enhanced_ttft.py --test ollama --baseline ollama --judge ollama 

# Specific optimizations
python latest_arena_hard_enhanced_ttft.py --test ollama --optimizations baseline smart_query_routing enhanced_caching

# Specific categories
python latest_arena_hard_enhanced_ttft.py --test ollama --categories STEM Coding Math

# Skip generation (use existing outputs)
python latest_arena_hard_enhanced_ttft.py --test ollama --skip-generation
```



