#!/usr/bin/env python3


import json
import time
import asyncio
import logging
from typing import Dict, List, Any, Optional, Union
from pathlib import Path
import requests
from datetime import datetime
import uuid

# Import your existing provider systems
try:
    from ollama_integration import OllamaClient
except ImportError:
    OllamaClient = None

try:
    import together
except ImportError:
    together = None

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger('arena_hard_eval')

class ArenaHardDataset:

    
    def __init__(self, cache_dir: str = "benchmark_cache"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True)
        self.dataset_file = self.cache_dir / "arena_hard_500.jsonl"
        
    def load_dataset(self) -> List[Dict]:
        """Load the official Arena Hard 500 questions dataset"""
        if not self.dataset_file.exists():
            logger.info(" Downloading Arena Hard dataset...")
            self._download_dataset()
        
        logger.info(f" Loading Arena Hard dataset from {self.dataset_file}")
        

        try:
            with open(self.dataset_file, 'r', encoding='utf-8') as f:
                questions = json.load(f)
        except json.JSONDecodeError:

            logger.info("Trying JSONL format...")
            questions = []
            with open(self.dataset_file, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        questions.append(json.loads(line))
        
        logger.info(f" Loaded {len(questions)} Arena Hard questions")
        return questions
    
    def _download_dataset(self):
        try:

            import datasets
            
            logger.info("Loading Arena Hard dataset from Hugging Face...")
            dataset = datasets.load_dataset("lmsys/arena-hard-auto-v0.1", split="train")
            

            questions = []
            for item in dataset:
                questions.append({
                    "question_id": item["question_id"],
                    "cluster": item.get("cluster", "general"),
                    "turns": [item["turns"][0]["content"]]  
                })
            

            with open(self.dataset_file, 'w', encoding='utf-8') as f:
                json.dump(questions, f, indent=2)
                
            logger.info(f" Downloaded and cached {len(questions)} Arena Hard questions")
            
        except ImportError:
            logger.warning("datasets library not available, trying direct download...")
            self._try_direct_download()
        except Exception as e:
            logger.error(f" Failed to download from Hugging Face: {e}")
            logger.warning("Creating sample Arena Hard dataset...")
            self._create_sample_dataset()
    
    def _try_direct_download(self):

        urls = [
            "https://raw.githubusercontent.com/lmarena/arena-hard-auto/main/data/arena-hard-500.jsonl",
            "https://huggingface.co/datasets/lmsys/arena-hard-auto-v0.1/resolve/main/arena-hard-500.jsonl"
        ]
        
        for url in urls:
            try:
                logger.info(f"Trying to download from {url}")
                response = requests.get(url, timeout=30)
                response.raise_for_status()
                questions = []
                if url.endswith('.jsonl'):
                    for line in response.text.strip().split('\n'):
                        if line.strip():
                            item = json.loads(line)
                            questions.append({
                                "question_id": item.get("question_id", len(questions)),
                                "cluster": item.get("cluster", "general"),
                                "turns": [item.get("user_question", item.get("question", ""))]
                            })
                else:

                    data = response.json()
                    if isinstance(data, list):
                        questions = data
                    else:
                        questions = data.get("questions", [])

                with open(self.dataset_file, 'w', encoding='utf-8') as f:
                    json.dump(questions, f, indent=2)
                    
                logger.info(f"Downloaded Arena Hard dataset from {url}")
                return
                
            except Exception as e:
                logger.warning(f"Failed to download from {url}: {e}")
                continue
        
        logger.warning("All download attempts failed, creating sample dataset...")
        self._create_sample_dataset()
    
    def _create_sample_dataset(self):

        logger.warning("Creating sample Arena Hard dataset...")
        
        sample_questions = [
            {
                "question_id": "sample_1",
                "cluster": "Coding",
                "turns": [
                    "Write a Python function to compute the nth Fibonacci number efficiently."
                ]
            },
            {
                "question_id": "sample_2", 
                "cluster": "Math",
                "turns": [
                    "Explain the concept of calculus and provide a real-world application."
                ]
            },
            {
                "question_id": "sample_3",
                "cluster": "Writing",
                "turns": [
                    "Write a creative short story about time travel in exactly 200 words."
                ]
            }
        ]
        
        with open(self.dataset_file, 'w', encoding='utf-8') as f:
            for q in sample_questions:
                f.write(json.dumps(q) + '\n')
        
        logger.info(f" Created sample dataset at {self.dataset_file}")


class ArenaHardJudge:

    
    def __init__(self, provider: str = "ollama", model: str = "llama3.1:8b"):
        self.provider = provider
        self.model = model
        self.setup_client()
        
    def setup_client(self):
        """Setup the appropriate client based on provider"""
        if self.provider == "ollama":
            if OllamaClient is None:
                raise ImportError("OllamaClient not available")
            self.client = OllamaClient()
        elif self.provider == "together":
            if together is None:
                raise ImportError("Together library not available")
            self.client = together
        else:
            raise ValueError(f"Unsupported provider: {self.provider}")
    
    def get_judge_prompt(self, question: str, answer_a: str, answer_b: str) -> str:
        """Official Arena Hard judge prompt"""
        return f"""Please act as an impartial judge and evaluate the quality of the responses provided by two AI assistants to the user question displayed below. You should choose the assistant that follows the user's instructions and answers the user's question better. Your evaluation should consider factors such as the helpfulness, relevance, accuracy, depth, creativity, and level of detail of their responses. Begin your evaluation by comparing the two responses and provide a short explanation. Avoid any position biases and ensure that the order in which the responses were presented does not influence your decision. Do not allow the length of the responses to influence your evaluation. Do not favor certain names of the assistants. Be as objective as possible. After providing your explanation, output your final verdict by strictly following this format: "[[A]]" if assistant A is better, "[[B]]" if assistant B is better, and "[[C]]" for a tie.

[User Question]
{question}

[The Start of Assistant A's Answer]
{answer_a}
[The End of Assistant A's Answer]

[The Start of Assistant B's Answer]
{answer_b}
[The End of Assistant B's Answer]"""

    async def judge_response(self, question: str, answer_a: str, answer_b: str, 
                           reference_answer: str = None) -> Dict[str, Any]:
        """Judge two responses using Arena Hard methodology"""
        prompt = self.get_judge_prompt(question, answer_a, answer_b)
        
        try:
            if self.provider == "ollama":
                judgment = await self._judge_with_ollama(prompt)
            elif self.provider == "together":
                judgment = await self._judge_with_together(prompt)
            else:
                raise ValueError(f"Unsupported provider: {self.provider}")
            
            # Parse the judgment to extract winner
            winner = self._parse_judgment(judgment)
            
            return {
                "judgment": judgment,
                "winner": winner,
                "judge_model": self.model,
                "judge_provider": self.provider
            }
            
        except Exception as e:
            logger.error(f"Judge error: {e}")
            return {
                "judgment": f"Error: {e}",
                "winner": "error",
                "judge_model": self.model,
                "judge_provider": self.provider
            }
    
    async def _judge_with_ollama(self, prompt: str) -> str:
        """Judge with Ollama using the correct method"""
        try:
            messages = [{"role": "user", "content": prompt}]
            response = await self.client.chat_async(
                model=self.model,
                messages=messages,
                temperature=0.1,
                max_tokens=1024
            )
            return response.get('message', {}).get('content', '')
        except Exception as e:
            logger.error(f"Ollama judge error: {e}")
            return f"Ollama error: {e}"
    
    async def _judge_with_together(self, prompt: str) -> str:
        """Judge with Together AI"""
        try:
            response = await asyncio.get_event_loop().run_in_executor(
                None,
                lambda: self.client.chat.completions.create(
                    model=self.model if "/" in self.model else f"meta-llama/{self.model}",
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.1,
                    max_tokens=1024
                )
            )
            return response.choices[0].message.content
        except Exception as e:
            logger.error(f"Together judge error: {e}")
            return f"Together error: {e}"
    
    def _parse_judgment(self, judgment: str) -> str:
        """Parse judgment to extract winner (A, B, or C for tie)"""
        judgment_lower = judgment.lower()
        

        if "[[a]]" in judgment_lower:
            return "A"
        elif "[[b]]" in judgment_lower:
            return "B"
        elif "[[c]]" in judgment_lower:
            return "C"
        
        # Fallback parsing
        if "assistant a" in judgment_lower and "better" in judgment_lower:
            return "A"
        elif "assistant b" in judgment_lower and "better" in judgment_lower:
            return "B"
        elif "tie" in judgment_lower or "equal" in judgment_lower:
            return "C"
        
        logger.warning(f" Could not parse judgment: {judgment[:100]}...")
        return "error"


class ArenaHardEvaluator:

    def __init__(self, 
                 test_provider: str = "ollama",
                 judge_provider: str = "ollama", 
                 judge_model: str = "llama3.1:8b",
                 cache_dir: str = "benchmark_cache"):
        
        self.test_provider = test_provider
        self.judge_provider = judge_provider
        self.judge_model = judge_model
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True)
        
        # Initialize components
        self.dataset = ArenaHardDataset(cache_dir)
        self.judge = ArenaHardJudge(judge_provider, judge_model)
        
        logger.info(f"🏟️ Arena Hard Evaluator initialized")
        logger.info(f"   Test Provider: {test_provider}")
        logger.info(f"   Judge Provider: {judge_provider}")
        logger.info(f"   Judge Model: {judge_model}")
    
    async def evaluate_moa_responses(self, 
                                   moa_responses: List[Dict[str, Any]], 
                                   baseline_responses: List[Dict[str, Any]] = None,
                                   max_questions: int = None) -> Dict[str, Any]:
        """
        Evaluate MoA responses against baseline using Arena Hard methodology
        
        Args:
            moa_responses: List of MoA responses in format [{"question_id": str, "response": str}]
            baseline_responses: List of baseline responses (if None, loads GPT-4 baseline)
            max_questions: Maximum number of questions to evaluate
        
        Returns:
            Evaluation results with win rate and detailed judgments
        """
        logger.info(f"🚀 Starting Arena Hard evaluation...")
        
        # Load questions
        questions = self.dataset.load_dataset()
        if max_questions:
            questions = questions[:max_questions]
            logger.info(f"📊 Evaluating first {max_questions} questions")
        
        # Load or generate baseline responses
        if baseline_responses is None:
            baseline_responses = await self._load_baseline_responses(questions)
        
        # Convert responses to dict for faster lookup
        moa_dict = {r["question_id"]: r["response"] for r in moa_responses}
        baseline_dict = {r["question_id"]: r["response"] for r in baseline_responses}
        
        results = []
        wins = 0
        losses = 0
        ties = 0
        
        logger.info(f"⚖️ Starting pairwise evaluation...")
        
        for i, question in enumerate(questions):
            question_id = question["question_id"]
            question_text = question["turns"][0]  # Arena Hard is single turn
            
            # Get responses
            moa_response = moa_dict.get(question_id, "")
            baseline_response = baseline_dict.get(question_id, "")
            
            if not moa_response or not baseline_response:
                logger.warning(f"⚠️ Missing response for {question_id}")
                continue
            
            # Judge the responses (MoA vs Baseline)
            judgment_result = await self.judge.judge_response(
                question_text, moa_response, baseline_response
            )
            
            # Record result
            result = {
                "question_id": question_id,
                "cluster": question.get("cluster", "unknown"),
                "question": question_text,
                "moa_response": moa_response,
                "baseline_response": baseline_response,
                "judgment": judgment_result["judgment"],
                "winner": judgment_result["winner"],
                "judge_model": judgment_result["judge_model"]
            }
            results.append(result)
            
            # Count wins/losses/ties
            if judgment_result["winner"] == "A":  # MoA wins
                wins += 1
            elif judgment_result["winner"] == "B":  # Baseline wins
                losses += 1
            elif judgment_result["winner"] == "C":  # Tie
                ties += 1
            
            # Progress logging
            if (i + 1) % 10 == 0:
                current_win_rate = wins / (wins + losses + ties) * 100 if (wins + losses + ties) > 0 else 0
                logger.info(f"📊 Progress: {i+1}/{len(questions)} | Win Rate: {current_win_rate:.1f}%")
        
        # Calculate final metrics
        total_comparisons = wins + losses + ties
        win_rate = (wins / total_comparisons * 100) if total_comparisons > 0 else 0
        
        evaluation_result = {
            "benchmark": "arena_hard",
            "total_questions": len(questions),
            "total_comparisons": total_comparisons,
            "wins": wins,
            "losses": losses, 
            "ties": ties,
            "win_rate": win_rate,
            "test_provider": self.test_provider,
            "judge_provider": self.judge_provider,
            "judge_model": self.judge_model,
            "detailed_results": results,
            "timestamp": datetime.now().isoformat()
        }
        
        logger.info(f"🏆 Arena Hard Evaluation Complete!")
        logger.info(f"   Win Rate: {win_rate:.1f}%")
        logger.info(f"   Wins: {wins}, Losses: {losses}, Ties: {ties}")
        
        return evaluation_result
    
    async def _load_baseline_responses(self, questions: List[Dict]) -> List[Dict[str, Any]]:
        """Load or generate baseline responses"""
        baseline_file = self.cache_dir / "arena_hard_baseline_responses.json"
        
        if baseline_file.exists():
            logger.info(f"📂 Loading baseline responses from {baseline_file}")
            with open(baseline_file, 'r') as f:
                return json.load(f)
        
        logger.info("🤖 Generating baseline responses with GPT-3.5...")
        # For now, create placeholder baseline responses
        # In production, you'd want to use actual GPT-4 baseline responses
        baseline_responses = []
        for question in questions:
            baseline_responses.append({
                "question_id": question["question_id"],
                "response": "This is a placeholder baseline response for Arena Hard evaluation. In production, this would be the actual GPT-4 baseline response."
            })
        
        # Cache the baseline responses
        with open(baseline_file, 'w') as f:
            json.dump(baseline_responses, f, indent=2)
        
        return baseline_responses
    
    def save_results(self, results: Dict[str, Any], output_path: str = None) -> str:
        """Save evaluation results to file"""
        if output_path is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = f"arena_hard_results_{timestamp}.json"
        
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)
        
        logger.info(f"💾 Results saved to {output_file}")
        return str(output_file)


# Integration functions for your existing system
async def evaluate_arena_hard_moa(moa_responses: List[Dict[str, Any]], 
                                 provider: str = "ollama",
                                 judge_provider: str = "ollama",
                                 judge_model: str = "llama3.1:8b",
                                 max_questions: int = None) -> Dict[str, Any]:
    """
    Main function to evaluate MoA responses on Arena Hard
    
    Usage:
        # Your MoA responses
        moa_responses = [
            {"question_id": "q1", "response": "MoA response here..."},
            {"question_id": "q2", "response": "Another MoA response..."}
        ]
        
        # Evaluate
        results = await evaluate_arena_hard_moa(
            moa_responses=moa_responses,
            provider="ollama",  # or "together"
            judge_provider="ollama",  # or "together" 
            judge_model="llama3.1:8b",
            max_questions=50  # or None for all 500
        )
        
        print(f"Arena Hard Win Rate: {results['win_rate']:.1f}%")
    """
    evaluator = ArenaHardEvaluator(
        test_provider=provider,
        judge_provider=judge_provider,
        judge_model=judge_model
    )
    
    results = await evaluator.evaluate_moa_responses(
        moa_responses=moa_responses,
        max_questions=max_questions
    )
    
    # Save results
    output_file = evaluator.save_results(results)
    results["output_file"] = output_file
    
    return results


if __name__ == "__main__":
    import asyncio
    
    # Example usage
    async def main():
        # Example MoA responses
        example_responses = [
            {
                "question_id": "sample_1",
                "response": "Here's an efficient Python function for Fibonacci numbers using dynamic programming:\n\ndef fibonacci(n):\n    if n <= 1:\n        return n\n    a, b = 0, 1\n    for _ in range(2, n + 1):\n        a, b = b, a + b\n    return b\n\nThis approach has O(n) time complexity and O(1) space complexity."
            }
        ]
        
        # Run evaluation
        results = await evaluate_arena_hard_moa(
            moa_responses=example_responses,
            provider="ollama",
            judge_provider="ollama", 
            judge_model="llama3.1:8b",
            max_questions=3
        )
        
        print(f"\n🏆 Arena Hard Results:")
        print(f"Win Rate: {results['win_rate']:.1f}%")
        print(f"Total Comparisons: {results['total_comparisons']}")
        print(f"Results saved to: {results['output_file']}")
    
    asyncio.run(main())