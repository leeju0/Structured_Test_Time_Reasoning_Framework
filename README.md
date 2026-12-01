## Dynamic DAG Construction for Structured Test-Time Reasoning under Resource Constraints

### Abstract
Recent advances in language model reasoning have largely relied on frontier LLMs, whose high inference cost, API dependency, and latency limit practical deployment in resource-constrained settings. Although local and low-bit quantized models offer practical alternatives for single-GPU or on-device deployment, reliable reasoning on complex tasks remains challenging. Existing reasoning methods, including Chain-of-Thought (CoT), ReAct, Tree of Thoughts (ToT), and Graph of Thoughts (GoT), have been effective with large-scale LLMs, but their effectiveness does not necessarily transfer to resource-constrained local models. In this paper, we propose a structured test-time reasoning framework based on Dynamic DAG Construction. Drawing design inspiration from cognitive-science literature on human problem-solving processes, the framework modularizes reasoning into reusable Atomic Thinking components and dynamically reassembles them into a task-specific directed acyclic graph. This design enables dependency-aware structured reasoning while limiting unnecessary inference expansion, and its modular interface permits flexible extension and composition of external tools. Across diverse benchmarks and two 4-bit 20B--30B local models, our framework achieves performance comparable to or exceeding representative reasoning baselines with roughly seven model calls per problem

<p align="center">
  <img src="figure1.png" width="700" alt="Framework overview">
</p>

---

## 🚀 Quick Start

### 1. Environment Setup

#### Requirements
- Python 3.8+
- CUDA-compatible GPU (recommended)
- Conda or venv

#### Create and Activate Environment

**Using Conda:**
```bash
conda create -n esrf python=3.10
conda activate esrf
```

**Using venv:**
```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
venv\Scripts\activate  # Windows
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

**Required packages:**
- `llama-cpp-python==0.3.14` - LLM inference engine
- `networkx==3.4.2` - DAG construction and management
- `matplotlib==3.10.6` - DAG visualization

### 3. Download and Configure Model

This framework uses **[google/gemma-3-27b-it-qat-q4_0-gguf](https://huggingface.co/google/gemma-3-27b-it-qat-q4_0-gguf)** via `llama-cpp-python`.

#### Model Specifications
- **Model**: [google/gemma-3-27b-it-qat-q4_0-gguf](https://huggingface.co/google/gemma-3-27b-it-qat-q4_0-gguf)
- **Size**: 17.2 GB (4-bit quantization with QAT)
- **Context**: 128K tokens (configured to 7K by default)
- **Languages**: 140+ languages
- **Format**: GGUF
- **Library**: `llama-cpp-python==0.3.14`

#### Download the Model

**Step 1: Install Hugging Face CLI**
```bash
pip install huggingface-hub
```

**Step 2: Login to Hugging Face** (required for gated models)
```bash
huggingface-cli login
```

**Step 3: Download the model**
```bash
huggingface-cli download google/gemma-3-27b-it-qat-q4_0-gguf \
  --local-dir ./models
```

**Step 4: Set the model path**
```bash
export MODEL_PATH="./models/gemma-3-27b-it-q4_0.gguf"
```

Or modify in `src/config.py`:
```python
model_path=os.environ.get(
    "MODEL_PATH",
    "./models/gemma-3-27b-it-q4_0.gguf",
)
```

#### How It Works

The framework loads the model using `llama-cpp-python`:

```python
from llama_cpp import Llama

llm = Llama(
    model_path=settings.model_path,  # Path to GGUF file
    n_gpu_layers=settings.n_gpu_layers,  # -1 for full GPU offload
    n_ctx=settings.n_ctx,  # 7000 tokens by default
    verbose=settings.verbose,
)
```

### 4. Run the Framework

#### Interactive Mode
```bash
python run.py
```

This starts an interactive session where you can ask questions:
```
Question: What is the capital of France?
```

#### Single Query Mode
```bash
python run.py -p "What is the capital of France?"
```

---

## 🔧 Configuration

### Environment Variables

Configure the framework behavior using environment variables:

| Variable | Description | Default |
|----------|-------------|---------|
| `MODEL_PATH` | Path to GGUF model file | `...` |
| `CUDA` | GPU device ID | `1` |
| `N_CTX` | Context length | `7000` |
| `N_GPU_LAYERS` | GPU layers (-1 for max) | `-1` |
| `VERBOSE` | LLM verbose output | `False` |
| `SHOW_LOGS` | Show execution logs | `False` |

**Example:**
```bash
export MODEL_PATH="/path/to/model.gguf"
export CUDA="0"
export SHOW_LOGS="1"
python run.py
```

---

## 📁 Project Structure

```
Structured_Test_Time_Reasoning_Framework
├── run.py                    # Main CLI entrypoint
├── requirements.txt          # Python dependencies
├── README.md                 # This file
├── figure1.png               # Framework overview
├── reasoning_trace.jsonl     # Default JSONL output (auto-created)
└── src/
    ├── core.py               # Core DAG planning/execution + JSONL logging
    ├── prompts.py            # Prompt templates (planning + final answer)
    ├── output_utils.py       # Printing / DAG visualization helpers
    ├── config.py             # Configuration management (env vars)
    ├── dag_generate.py       # DAG construction logic
    ├── atomic_thinking_library.py  # Atomic reasoning actions + model call wrapper
    └── serve.py              # HTTP server (optional)
```

---

## 🎯 Reasoning Actions

The framework includes 9 atomic reasoning actions:

| Action | Paper Name | Description |
|--------|-----------|-------------|
| `extract_core_facts` | Extract_Core_Facts | Identify essential facts and conditions |
| `list_assumptions` | List_Assumptions | List explicit and implicit assumptions |
| `break_into_steps` | Deconstruct_Problem | Break problem into executable steps |
| `timeline_causal_chain` | Trace_Causal_Chain | Organize events in chronological order |
| `infer_typical_behavior` | Predict_Social_Behavior | Predict typical human behavior |
| `draw_causal_graph` | Map_Causual_Graph | Visualize causal relationships |
| `generate_counterfactuals` | Simulate_Counterfactuals | Imagine alternative scenarios |
| `top_down_reasoning` | Deductive_Synthesis | Reason from big picture to details |
| `bottom_up_reasoning` | Inductive_Abstraction | Infer structure from details |

---

## 📊 Output Format

The framework provides structured output with clear visual separators:

```
================================================================================
Question
================================================================================
What is the capital of France?
================================================================================


Step 0 | Extract_Core_Facts
--------------------------------------------------------------------------------
The capital of France is Paris.
--------------------------------------------------------------------------------


Step 1 | Deconstruct_Problem
--------------------------------------------------------------------------------
Here's a step-by-step breakdown to determine the capital of France:

1. **Identify the relevant information:** The 'Reference Context' states "The capital of France is Paris."
2. **Extract the capital city:** From the statement, the capital of France is explicitly identified as "Paris".
3. **State the answer:** Therefore, the capital of France is Paris.
--------------------------------------------------------------------------------


================================================================================
Reasoning DAG Structure
================================================================================

Actions:
  • [extract_core_facts#1] Extract_Core_Facts
        └─ reason : To identify the key information needed to answer the question.
  • [break_into_steps#1] Deconstruct_Problem
        └─ reason : To solve the problem in a structured manner.
  • [Prior Knowledge Reasoning#1] Prior Knowledge Reasoning
        └─ reason : To recall the capital of France from existing knowledge.

Dependencies:
  Extract_Core_Facts → Deconstruct_Problem
  Deconstruct_Problem → Prior Knowledge Reasoning#1

Execution Order:
  Step 0: Extract_Core_Facts
  Step 1: Deconstruct_Problem
  Step 2: Prior Knowledge Reasoning
================================================================================

================================================================================
Final Answer
================================================================================
Reason: The reference context directly states that the capital of France is Paris.

Answer: Paris
================================================================================

┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈
Response Complete
┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈
```

---

## 🔜 Upcoming release
- **Wiki-based web search** (Wikipedia/web search integration)
- **RAG-based memory search** (retrieval over a persistent memory store)

An extended version including the features above will be released soon.

---
