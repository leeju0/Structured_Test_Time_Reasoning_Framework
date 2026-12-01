import os
import argparse
from llama_cpp import Llama
import logging
from src.core import solve as core_solve, create_call_slm, init_llm
from src.config import get_settings, apply_cuda_visible_devices

logger = logging.getLogger("Structured_Test_Time_Reasoning_Framewor")

settings = get_settings()
apply_cuda_visible_devices(settings)

llm = Llama(
    model_path=settings.model_path,
    n_gpu_layers=settings.n_gpu_layers,
    n_ctx=settings.n_ctx,
    verbose=settings.verbose,
)

call_slm = create_call_slm(llm)

init_llm(llm, call_fn=call_slm)


def print_structured_output(user_input: str, result: dict) -> None:
    """Structured output format - display final answer only"""
    # Question is already output in _emit_event
    
    print("="*80)
    print("Final Answer")
    print("="*80)
    if result.get("final_reason"):
        print(f"Reason: {result['final_reason']}")
        print()
    print(f"Answer: {result.get('final_answer')}")
    print("="*80)
    
    # Clear end marker for the session
    print("\n" + "┈"*80)
    print("Response Complete")
    print("┈"*80 + "\n")

if __name__ == "__main__":
    if settings.show_logs:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        )
    else:
        logging.basicConfig(
            level=logging.WARNING,
            format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        )
    
    parser = argparse.ArgumentParser(description="Run inference on a single input and output the result.")
    parser.add_argument("-p", "--prompt", type=str, help="Question prompt")
    args = parser.parse_args()
    
    if args.prompt and args.prompt.strip():
        user_input = args.prompt.strip()
        result = core_solve(user_input)
        print_structured_output(user_input, result)
    else:
        print("\n" + "="*80)
        print("Interactive Mode")
        print("="*80)
        print("Enter your question. Press Enter on empty line or type 'exit'/'quit' to leave.")
        print("="*80 + "\n")
        
        while True:
            try:
                user_input = input("Question: ").strip()
            except EOFError:
                break
            if not user_input or user_input.lower() in ("exit", "quit"):
                print("\nExiting.\n")
                break
            result = core_solve(user_input)
            print_structured_output(user_input, result)
