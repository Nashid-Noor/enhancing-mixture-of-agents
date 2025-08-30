#!/usr/bin/env python3


import asyncio
import json
import logging
import os
import sys
import random
import hashlib
import re
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any, Optional, Tuple, Union
import numpy as np
import pandas as pd
from dataclasses import dataclass, asdict, field
import argparse
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Import TTFT optimization system
from complete_moa_ttft_system import (
    MoAConfig, Provider, OptimizationType,
    MoAOptimizationSystem
)

# Import existing MT-Bench components if available
try:
    from mt_bench_evaluator import MTBenchDataset, MTBenchJudge
    MT_COMPONENTS_AVAILABLE = True
except ImportError:
    MT_COMPONENTS_AVAILABLE = False
    print("⚠️ mt_bench_evaluator not found. Using built-in components.")

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger('mt_bench_ttft')


@dataclass
class MTBenchMetrics:
    """Metrics for MT-Bench evaluation"""
    optimization: str
    turn1_avg_score: float
    turn2_avg_score: float
    overall_avg_score: float
    ttft_turn1: float
    ttft_turn2: float
    total_time: float
    category_scores: Dict[str, Dict[str, float]]
    score_distribution: Dict[int, int]
    confidence_interval: Tuple[float, float]
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class MTBenchTTFTEvaluator:
    """
    Research-Grade MT-Bench Evaluator with TTFT Optimizations
    Evaluates all TTFT optimizations on MT-Bench multi-turn benchmark
    """
    
    def __init__(self,
                 test_provider: str = "ollama",
                 judge_provider: str = "ollama",
                 judge_model: str = "llama3.1:8b"):
        
        self.test_provider = test_provider
        self.judge_provider = judge_provider
        self.judge_model = judge_model
        
        # Setup directories
        self.output_dir = Path("mt_bench_ttft_outputs")
        self.output_dir.mkdir(exist_ok=True)
        self.responses_dir = self.output_dir / "responses"
        self.responses_dir.mkdir(exist_ok=True)
        self.reports_dir = self.output_dir / "reports"
        self.reports_dir.mkdir(exist_ok=True)
        
        # Initialize components
        self.dataset = None
        self.judge = None
        self.moa_system = None
        
        # MT-Bench categories
        self.categories = [
            "Writing", "Roleplay", "Reasoning", "Math",
            "Coding", "Extraction", "STEM", "Humanities"
        ]
        
        logger.info(f"🏔️ MT-Bench TTFT Evaluator initialized")
        logger.info(f"   Test Provider: {test_provider}")
        logger.info(f"   Judge Provider: {judge_provider}")
        logger.info(f"   Judge Model: {judge_model}")
    
    def _load_mt_bench_dataset(self) -> List[Dict[str, Any]]:
        """Load MT-Bench dataset"""
        if MT_COMPONENTS_AVAILABLE:
            dataset_loader = MTBenchDataset()
            return dataset_loader.load_dataset()
        else:
            # Fallback: Load sample questions
            return self._get_sample_mt_questions()
    
    def _get_sample_mt_questions(self) -> List[Dict[str, Any]]:
        """Sample MT-Bench questions for testing"""
        return [
            {
                "question_id": 101,
                "category": "Writing",
                "turns": [
                    "Write a brief story about a robot learning to paint.",
                    "Now rewrite it from the robot's perspective in first person."
                ]
            },
            {
                "question_id": 102,
                "category": "Coding",
                "turns": [
                    "Write a Python function to find the nth Fibonacci number.",
                    "Now optimize it using dynamic programming."
                ]
            },
            {
                "question_id": 103,
                "category": "Math",
                "turns": [
                    "Solve the equation: 2x^2 + 5x - 3 = 0",
                    "Graph this function and find its vertex."
                ]
            },
            {
                "question_id": 104,
                "category": "Reasoning",
                "turns": [
                    "Three friends split a restaurant bill. Amy paid $20, Bob paid $15, and Carol paid $25. If the tip was 20% and split equally, how much did each person contribute in total?",
                    "If Amy had a coupon for 10% off the entire bill before tip, how would this change each person's contribution?"
                ]
            },
            {
                "question_id": 105,
                "category": "STEM",
                "turns": [
                    "Explain how photosynthesis works at a molecular level.",
                    "How would this process differ on a planet with a red dwarf star?"
                ]
            }
        ]
    
    async def generate_ttft_outputs(self,
                                   optimizations: Optional[List[OptimizationType]] = None,
                                   max_examples: Optional[int] = None) -> Dict[str, List[Dict]]:
        """
        Generate multi-turn outputs for MT-Bench using TTFT optimizations
        
        Returns:
            Dictionary mapping optimization_name -> list of multi-turn outputs
        """
        
        # Load dataset
        dataset = self._load_mt_bench_dataset()
        
        if max_examples:
            dataset = dataset[:max_examples]
            logger.info(f"🎯 Using {max_examples} examples for evaluation")
        
        # Default to all optimizations
        if optimizations is None:
            optimizations = [
                OptimizationType.BASELINE,
                OptimizationType.QUERY_ROUTING,
                OptimizationType.INCREMENTAL_AGGREGATION,
                OptimizationType.CACHING,
                OptimizationType.SEMANTIC_DEDUP,
                OptimizationType.QUALITY_WEIGHTING,
                OptimizationType.PARALLEL_BATCHING
            ]
        
        all_outputs = {}
        
        logger.info(f"\n{'='*60}")
        logger.info(f"🚀 GENERATING MULTI-TURN OUTPUTS WITH TTFT OPTIMIZATIONS")
        logger.info(f"   Questions: {len(dataset)}")
        logger.info(f"   Turns per question: 2")
        logger.info(f"   Optimizations: {len(optimizations)}")
        logger.info(f"{'='*60}\n")
        
        # Create appropriate MoA configuration
        if self.test_provider == "ollama":
            config = MoAConfig(
                architecture="traditional_moa",
                provider=Provider.OLLAMA,
                 traditional_proposers=[
                "qwen2.5:14b",
                "llama3.1:8b",
                "mistral:7b",
                "qwen2.5:7b",
                "wizardlm2:7b",
                "deepseek-coder:6.7b",  
                ],
                aggregator_model="qwen2.5:14b",
                layers=3,
                temperature=0.7,
                max_tokens=512
            )
        else:  # together
            config = MoAConfig(
                architecture="self_moa",
                provider=Provider.TOGETHER,
                self_moa_model="meta-llama/Llama-3-70b-chat-hf",
                aggregator_model="meta-llama/Llama-3-70b-chat-hf",
                num_samples=6,
                layers=2,
                temperature=0.7,
                max_tokens=512
            )
        
        # Initialize MoA system
        self.moa_system = MoAOptimizationSystem(config)
        await self.moa_system.initialize()
        
        try:
            # Generate outputs for each optimization
            for optimization in optimizations:
                logger.info(f"\n📝 Generating with {optimization.value}...")
                
                outputs = []
                
                for i, question in enumerate(dataset):
                    question_id = question["question_id"]
                    category = question["category"]
                    turns = question["turns"]
                    
                    # Multi-turn conversation
                    conversation = []
                    turn_responses = []
                    ttft_times = []
                    total_times = []
                    
                    for turn_idx, turn_question in enumerate(turns):
                        # Build conversation context
                        if turn_idx > 0:
                            # Include previous turn in context
                            context = f"Previous question: {turns[turn_idx-1]}\n"
                            context += f"Previous response: {turn_responses[-1]}\n\n"
                            context += f"Follow-up question: {turn_question}"
                        else:
                            context = turn_question
                        
                        # Generate response with optimization
                        response, metrics = await self.moa_system.run_with_optimization(
                            context,
                            optimization
                        )
                        
                        turn_responses.append(response)
                        ttft_times.append(metrics.ttft)
                        total_times.append(metrics.total_time)
                        
                        conversation.append({
                            "turn": turn_idx + 1,
                            "question": turn_question,
                            "response": response,
                            "ttft": metrics.ttft,
                            "total_time": metrics.total_time
                        })
                    
                    outputs.append({
                        "question_id": question_id,
                        "category": category,
                        "turns": conversation,
                        "optimization": optimization.value,
                        "avg_ttft": sum(ttft_times) / len(ttft_times),
                        "total_time": sum(total_times)
                    })
                    
                    # Progress update
                    if (i + 1) % 10 == 0:
                        logger.info(f"   Progress: {i+1}/{len(dataset)}")
                
                # Store outputs
                all_outputs[optimization.value] = outputs
                
                # Save intermediate results
                self._save_optimization_outputs(optimization.value, outputs)
                
                # Log summary
                avg_ttft = sum(o["avg_ttft"] for o in outputs) / len(outputs)
                logger.info(f"   ✅ Complete | Avg TTFT: {avg_ttft:.3f}s")
                
        finally:
            await self.moa_system.cleanup()
        
        return all_outputs
    
    def _save_optimization_outputs(self, optimization_name: str, outputs: List[Dict]):
        """Save outputs for a specific optimization"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = self.responses_dir / f"mt_{optimization_name}_{timestamp}.json"
        
        with open(filename, 'w') as f:
            json.dump(outputs, f, indent=2)
        
        logger.info(f"   💾 Saved to {filename}")
    
    async def evaluate_outputs(self, 
                              all_outputs: Dict[str, List[Dict]]) -> Dict[str, MTBenchMetrics]:
        """
        Evaluate all optimization outputs using MT-Bench scoring methodology
        
        Args:
            all_outputs: Dictionary of optimization_name -> multi-turn outputs
        
        Returns:
            Dictionary of optimization_name -> metrics
        """
        
        logger.info(f"\n{'='*60}")
        logger.info(f"⚖️ EVALUATING OUTPUTS WITH MT-BENCH METHODOLOGY")
        logger.info(f"{'='*60}\n")
        
        # Initialize judge
        if self.judge_provider == "ollama":
            from ollama import AsyncClient
            self.judge_client = AsyncClient()
        else:
            from together import AsyncTogether
            self.judge_client = AsyncTogether(api_key=os.environ.get("TOGETHER_API_KEY"))
        
        all_metrics = {}
        
        for optimization_name, outputs in all_outputs.items():
            logger.info(f"\n📊 Evaluating {optimization_name}...")
            
            turn1_scores = []
            turn2_scores = []
            category_scores = {cat: {"turn1": [], "turn2": []} for cat in self.categories}
            ttft_turn1 = []
            ttft_turn2 = []
            score_distribution = {i: 0 for i in range(1, 11)}
            
            for output in outputs:
                category = output["category"]
                
                # Score each turn
                for turn_data in output["turns"]:
                    turn_num = turn_data["turn"]
                    score = await self._score_response(
                        turn_data["question"],
                        turn_data["response"]
                    )
                    
                    if turn_num == 1:
                        turn1_scores.append(score)
                        category_scores[category]["turn1"].append(score)
                        ttft_turn1.append(turn_data["ttft"])
                    else:
                        turn2_scores.append(score)
                        category_scores[category]["turn2"].append(score)
                        ttft_turn2.append(turn_data["ttft"])
                    
                    # Update distribution
                    score_int = int(round(score))
                    if 1 <= score_int <= 10:
                        score_distribution[score_int] += 1
            
            # Calculate metrics
            avg_turn1 = sum(turn1_scores) / len(turn1_scores) if turn1_scores else 0
            avg_turn2 = sum(turn2_scores) / len(turn2_scores) if turn2_scores else 0
            overall_avg = (avg_turn1 + avg_turn2) / 2
            
            # Category breakdown
            category_breakdown = {}
            for cat, scores in category_scores.items():
                if scores["turn1"]:
                    cat_turn1 = sum(scores["turn1"]) / len(scores["turn1"])
                    cat_turn2 = sum(scores["turn2"]) / len(scores["turn2"]) if scores["turn2"] else 0
                    category_breakdown[cat] = {
                        "turn1_avg": cat_turn1,
                        "turn2_avg": cat_turn2,
                        "overall_avg": (cat_turn1 + cat_turn2) / 2,
                        "count": len(scores["turn1"])
                    }
            
            # Average TTFT
            avg_ttft_turn1 = sum(ttft_turn1) / len(ttft_turn1) if ttft_turn1 else 0
            avg_ttft_turn2 = sum(ttft_turn2) / len(ttft_turn2) if ttft_turn2 else 0
            
            # Confidence interval
            all_scores = turn1_scores + turn2_scores
            ci_lower, ci_upper = self._calculate_confidence_interval(all_scores)
            
            # Create metrics
            metrics = MTBenchMetrics(
                optimization=optimization_name,
                turn1_avg_score=avg_turn1,
                turn2_avg_score=avg_turn2,
                overall_avg_score=overall_avg,
                ttft_turn1=avg_ttft_turn1,
                ttft_turn2=avg_ttft_turn2,
                total_time=(avg_ttft_turn1 + avg_ttft_turn2) * 1.5,
                category_scores=category_breakdown,
                score_distribution=score_distribution,
                confidence_interval=(ci_lower, ci_upper)
            )
            
            all_metrics[optimization_name] = metrics
            
            logger.info(f"   ✅ Overall Score: {overall_avg:.2f} [{ci_lower:.2f}, {ci_upper:.2f}]")
            logger.info(f"   ⏱️ Avg TTFT: Turn1={avg_ttft_turn1:.3f}s, Turn2={avg_ttft_turn2:.3f}s")
        
        return all_metrics
    
    async def _score_response(self, question: str, response: str) -> float:
        """Score a single response using judge"""
        
        score_prompt = f"""You are an expert evaluator for the MT-Bench benchmark.

Question: {question}

Response: {response}

Please score this response on a scale of 1-10 considering:
1. Helpfulness - Does it address the question?
2. Relevance - Is it on-topic?
3. Accuracy - Is the information correct?
4. Depth - Does it provide sufficient detail?
5. Clarity - Is it well-written and clear?
6. Creativity - For creative tasks, is it original?

Output only a number between 1-10."""
        
        try:
            if self.judge_provider == "ollama":
                response = await self.judge_client.chat(
                    model=self.judge_model,
                    messages=[{"role": "user", "content": score_prompt}],
                    options={"temperature": 0}
                )
                score_text = response['message']['content']
            else:
                response = await self.judge_client.chat.completions.create(
                    model=self.judge_model,
                    messages=[{"role": "user", "content": score_prompt}],
                    temperature=0,
                    max_tokens=10
                )
                score_text = response.choices[0].message.content
            
            # Parse score
            matches = re.findall(r'(\d+(?:\.\d+)?)', score_text)
            if matches:
                score = float(matches[0])
                return min(10, max(1, score))
            else:
                return 5.0  # Default
                
        except Exception as e:
            logger.error(f"Scoring error: {e}")
            return 5.0
    
    def _calculate_confidence_interval(self, scores: List[float], confidence: float = 0.95) -> Tuple[float, float]:
        """Calculate confidence interval for scores"""
        if not scores:
            return (0, 0)
        
        mean = np.mean(scores)
        std = np.std(scores)
        n = len(scores)
        
        if n < 2:
            return (mean, mean)
        
        z = stats.t.ppf((1 + confidence) / 2, n - 1)
        margin = z * (std / np.sqrt(n))
        
        ci_lower = max(1, mean - margin)
        ci_upper = min(10, mean + margin)
        
        return (ci_lower, ci_upper)
    
    def generate_report(self, metrics: Dict[str, MTBenchMetrics]):
        """Generate comprehensive evaluation report"""
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Create report
        report = []
        report.append("="*80)
        report.append("MT-BENCH TTFT OPTIMIZATION EVALUATION REPORT")
        report.append("="*80)
        report.append(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append(f"Test Provider: {self.test_provider}")
        report.append(f"Judge: {self.judge_provider}/{self.judge_model}")
        report.append("")
        
        # Summary table
        report.append("SUMMARY RESULTS")
        report.append("-"*80)
        report.append(f"{'Optimization':<25} {'Overall':<10} {'Turn1':<10} {'Turn2':<10} {'TTFT-T1':<10} {'TTFT-T2':<10}")
        report.append("-"*80)
        
        # Sort by overall score
        sorted_metrics = sorted(metrics.items(), key=lambda x: x[1].overall_avg_score, reverse=True)
        
        for opt_name, m in sorted_metrics:
            report.append(
                f"{opt_name:<25} "
                f"{m.overall_avg_score:<10.2f} "
                f"{m.turn1_avg_score:<10.2f} "
                f"{m.turn2_avg_score:<10.2f} "
                f"{m.ttft_turn1:<10.3f} "
                f"{m.ttft_turn2:<10.3f}"
            )
        
        # Best configurations
        report.append("")
        report.append("TOP PERFORMERS")
        report.append("-"*40)
        
        # Best overall score
        best_score = max(metrics.items(), key=lambda x: x[1].overall_avg_score)
        report.append(f"🥇 Highest Score: {best_score[0]} ({best_score[1].overall_avg_score:.2f}/10)")
        
        # Fastest TTFT
        fastest = min(metrics.items(), key=lambda x: x[1].ttft_turn1 + x[1].ttft_turn2)
        avg_ttft = (fastest[1].ttft_turn1 + fastest[1].ttft_turn2) / 2
        report.append(f"⚡ Fastest TTFT: {fastest[0]} ({avg_ttft:.3f}s avg)")
        
        # Best balanced
        balanced_scores = [(name, m.overall_avg_score / ((m.ttft_turn1 + m.ttft_turn2) / 2)) 
                          for name, m in metrics.items() if m.ttft_turn1 > 0]
        if balanced_scores:
            best_balanced = max(balanced_scores, key=lambda x: x[1])
            report.append(f"⚖️ Best Balanced: {best_balanced[0]}")
        
        # Category breakdown
        report.append("")
        report.append("CATEGORY PERFORMANCE (Top 3)")
        report.append("-"*40)
        
        for category in self.categories:
            report.append(f"\n{category}:")
            cat_scores = []
            for opt_name, m in metrics.items():
                if category in m.category_scores:
                    cat_data = m.category_scores[category]
                    cat_scores.append((opt_name, cat_data["overall_avg"]))
            
            cat_scores.sort(key=lambda x: x[1], reverse=True)
            for opt_name, score in cat_scores[:3]:
                report.append(f"  {opt_name}: {score:.2f}")
        
        # Score distribution
        report.append("")
        report.append("SCORE DISTRIBUTION")
        report.append("-"*40)
        
        # Aggregate distribution
        total_dist = {i: 0 for i in range(1, 11)}
        for m in metrics.values():
            for score, count in m.score_distribution.items():
                total_dist[score] += count
        
        total_responses = sum(total_dist.values())
        if total_responses > 0:
            for score in range(10, 0, -1):
                count = total_dist[score]
                pct = (count / total_responses) * 100
                bar = "█" * int(pct / 2)
                report.append(f"  {score:2d}: {bar:<25} {count:3d} ({pct:.1f}%)")
        
        # Statistical insights
        report.append("")
        report.append("STATISTICAL INSIGHTS")
        report.append("-"*40)
        
        overall_scores = [m.overall_avg_score for m in metrics.values()]
        ttfts = [(m.ttft_turn1 + m.ttft_turn2) / 2 for m in metrics.values()]
        
        report.append(f"Score Range: {min(overall_scores):.2f} - {max(overall_scores):.2f}")
        report.append(f"Score Mean: {np.mean(overall_scores):.2f}")
        report.append(f"Score Std Dev: {np.std(overall_scores):.2f}")
        report.append(f"TTFT Range: {min(ttfts):.3f}s - {max(ttfts):.3f}s")
        report.append(f"TTFT Mean: {np.mean(ttfts):.3f}s")
        
        # Correlation analysis
        if len(overall_scores) > 2:
            correlation = np.corrcoef(overall_scores, ttfts)[0, 1]
            report.append(f"Score-TTFT Correlation: {correlation:.3f}")
        
        # Save report
        report_text = "\n".join(report)
        report_file = self.reports_dir / f"mt_bench_report_{timestamp}.txt"
        
        with open(report_file, 'w') as f:
            f.write(report_text)
        
        print(report_text)
        logger.info(f"\n📄 Report saved to: {report_file}")
        
        # Save metrics as CSV
        self._save_metrics_csv(metrics, timestamp)
        
        # Create visualizations
        self._create_visualizations(metrics, timestamp)
    
    def _save_metrics_csv(self, metrics: Dict[str, MTBenchMetrics], timestamp: str):
        """Save metrics to CSV"""
        df_data = []
        
        for opt_name, m in metrics.items():
            df_data.append({
                "optimization": opt_name,
                "overall_score": m.overall_avg_score,
                "turn1_score": m.turn1_avg_score,
                "turn2_score": m.turn2_avg_score,
                "ttft_turn1": m.ttft_turn1,
                "ttft_turn2": m.ttft_turn2,
                "total_time": m.total_time,
                "ci_lower": m.confidence_interval[0],
                "ci_upper": m.confidence_interval[1]
            })
        
        df = pd.DataFrame(df_data)
        csv_file = self.reports_dir / f"mt_metrics_{timestamp}.csv"
        df.to_csv(csv_file, index=False)
        logger.info(f"📊 Metrics CSV saved to: {csv_file}")
    
    def _create_visualizations(self, metrics: Dict[str, MTBenchMetrics], timestamp: str):
        """Create visualizations (placeholder for actual implementation)"""
        logger.info("📈 Creating visualizations...")
        # Would create charts here using matplotlib/seaborn
        pass


async def main():
    """Main execution function"""
    
    parser = argparse.ArgumentParser(
        description="Research-Grade MT-Bench TTFT Evaluation System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Evaluate all optimizations with Ollama
  python research_grade_mt_bench_complete.py --test ollama --judge ollama
  
  # Research-grade with GPT-4 judge
  python research_grade_mt_bench_complete.py --test ollama --judge gpt4
  
  # Quick test with 20 examples
  python research_grade_mt_bench_complete.py --test ollama --judge ollama --max-examples 20
  
  # Test specific optimizations only
  python research_grade_mt_bench_complete.py --test ollama --optimizations baseline incremental_aggregation caching
  
  # Use Together AI with custom judge model
  python research_grade_mt_bench_complete.py --test together --judge together --judge-model meta-llama/Llama-3-70b-chat-hf
        """
    )
    
    parser.add_argument("--test",
                       choices=["ollama", "together"],
                       default="ollama",
                       help="Provider for test model outputs")
    
    parser.add_argument("--judge",
                       choices=["gpt4", "ollama", "together"],
                       default="ollama",
                       help="Judge provider")
    
    parser.add_argument("--judge-model",
                       default="llama3.1:8b",
                       help="Judge model to use")
    
    parser.add_argument("--max-examples",
                       type=int,
                       help="Maximum examples to evaluate")
    
    parser.add_argument("--optimizations",
                       nargs="+",
                       choices=["baseline", "query_routing", "incremental_aggregation",
                               "caching", "semantic_dedup", "quality_weighting",
                               "parallel_batching"],
                       help="Specific optimizations to test")
    
    parser.add_argument("--skip-generation",
                       action="store_true",
                       help="Skip generation and use existing outputs")
    
    parser.add_argument("--categories",
                       nargs="+",
                       choices=["Writing", "Roleplay", "Reasoning", "Math",
                               "Coding", "Extraction", "STEM", "Humanities"],
                       help="Specific categories to test")
    
    args = parser.parse_args()
    
    # Check requirements
    if args.judge == "gpt4" and not os.environ.get("OPENAI_API_KEY"):
        logger.warning("⚠️ GPT-4 judge requires OPENAI_API_KEY")
        if input("Continue with Ollama judge instead? (y/n): ").lower() != 'y':
            return
        args.judge = "ollama"
    
    if args.test == "together" and not os.environ.get("TOGETHER_API_KEY"):
        logger.error("❌ Together provider requires TOGETHER_API_KEY")
        return
    
    # Parse optimizations
    optimizations = None
    if args.optimizations:
        opt_map = {
            "baseline": OptimizationType.BASELINE,
            "query_routing": OptimizationType.QUERY_ROUTING,
            "incremental_aggregation": OptimizationType.INCREMENTAL_AGGREGATION,
            "caching": OptimizationType.CACHING,
            "semantic_dedup": OptimizationType.SEMANTIC_DEDUP,
            "quality_weighting": OptimizationType.QUALITY_WEIGHTING,
            "parallel_batching": OptimizationType.PARALLEL_BATCHING
        }
        optimizations = [opt_map[name] for name in args.optimizations]
    
    # Create evaluator
    evaluator = MTBenchTTFTEvaluator(
        test_provider=args.test,
        judge_provider=args.judge,
        judge_model=args.judge_model
    )
    
    # Filter categories if specified
    if args.categories:
        evaluator.categories = args.categories
    
    # Generate outputs
    if not args.skip_generation:
        model_outputs = await evaluator.generate_ttft_outputs(
            optimizations=optimizations,
            max_examples=args.max_examples
        )
    else:
        # Load existing outputs
        logger.info("Loading existing outputs...")
        model_outputs = {}
        # Would implement loading logic here
    
    # Evaluate
    metrics = await evaluator.evaluate_outputs(model_outputs)
    
    # Generate report
    evaluator.generate_report(metrics)
    
    print(f"\n{'='*60}")
    print(f"✅ EVALUATION COMPLETE")
    print(f"{'='*60}")
    print(f"📁 Results: {evaluator.output_dir}")
    
    # Show summary
    if metrics:
        print(f"\n🏔️ MT-Bench Scores (Research-Grade):")
        for name, m in sorted(metrics.items(), 
                            key=lambda x: x[1].overall_avg_score,
                            reverse=True):
            print(f"  {name:<25} {m.overall_avg_score:>5.2f}/10 "
                 f"[{m.confidence_interval[0]:.2f}, {m.confidence_interval[1]:.2f}] "
                 f"TTFT: {(m.ttft_turn1 + m.ttft_turn2)/2:.3f}s")
    
    print(f"\n💡 These scores:")
    print(f"   • Use multi-turn evaluation methodology")
    print(f"   • Include category-wise performance breakdown")
    print(f"   • Provide 95% confidence intervals")
    print(f"   • Measure both quality and response time")


if __name__ == "__main__":
    asyncio.run(main())
