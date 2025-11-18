"""
Main Orchestrator for FAB Multi-Agent Financial Analysis System
"""

from typing import Literal, TypedDict, Optional
from operator import add
from typing import Annotated, List

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field
from dotenv import load_dotenv

from fab_config import ROUTER_MODEL, ROUTER_TEMPERATURE
# from fab_rag_agent import create_rag_agent, create_risk_analysis_rag, create_comparative_rag
from fab_rag_hybrid_agent import create_rag_agent, create_risk_analysis_rag, create_comparative_rag

from fab_calc_agent import (
    create_financial_calculation_agent,
    create_ratio_calculation_agent,
    create_trend_analysis_agent
)

load_dotenv()


 
# QUERY CLASSIFICATION
 

class QueryClassifier(BaseModel):
    """
    Classify financial queries by type and complexity
    """
    query_type: str = Field(
        description=(
            "Type of query. Must be one of: "
            "'simple_lookup', 'calculation_required', 'multi_hop', "
            "'temporal_comparison', 'risk_analysis', 'trend_analysis', "
            "'ratio_calculation', 'out_of_scope'"
        )
    )
    requires_calculation: bool = Field(
        description="Does the query require mathematical calculations?"
    )
    requires_multi_documents: bool = Field(
        description="Does the query need information from multiple documents?"
    )
    temporal_scope: Optional[str] = Field(
        description="Time periods mentioned (e.g., 'Q1_2024', 'Q3_2023-Q3_2024')",
        default=None
    )
    confidence: float = Field(
        description="Classification confidence score between 0 and 1",
        ge=0.0,
        le=1.0
    )
    reasoning: str = Field(
        description="Brief explanation of why this classification was chosen"
    )


 
# STATE DEFINITIONS
 

class InputState(TypedDict):
    question: str


class OutputState(TypedDict):
    answer: str
    query_type: Optional[str]
    agent_used: Optional[str]
    confidence: Optional[float]


class SharedState(InputState, OutputState):
    classification: Optional[dict]
    intermediate_results: Optional[dict]


 
# MAIN ORCHESTRATOR
 

class FABAnalysisOrchestrator:
    """
    Main orchestrator for FAB financial analysis system
    Routes queries to appropriate specialized agents
    """
    
    def __init__(self):
        """Initialize all agents and classifier"""
        
        # Initialize specialized agents
        self.rag_agent = create_rag_agent()
        self.calculation_agent = create_financial_calculation_agent()
        self.risk_agent = create_risk_analysis_rag()
        self.comparative_agent = create_comparative_rag()
        self.ratio_agent = create_ratio_calculation_agent()
        self.trend_agent = create_trend_analysis_agent()
        
        # Initialize classifier LLM
        self.classifier_llm = ChatOpenAI(
            model=ROUTER_MODEL,
            temperature=ROUTER_TEMPERATURE
        )
        
        # Build workflow
        self.workflow = self._create_workflow()
    
    def _create_query_classifier(self):
        """Create query classification chain"""
        
        system_prompt = """
You are a query classifier for FAB's financial analysis system.

Classify queries into these types:

1. **simple_lookup**: Single fact from one document
   - Example: "What was Q3 2024 net profit?"
   - Requires: Basic RAG retrieval

2. **calculation_required**: Needs mathematical operations
   - Example: "Calculate ROE for Q2 2024"
   - Example: "What's the YoY change in revenue?"
   - Requires: Calculation agent with tools

3. **ratio_calculation**: Specifically asks for financial ratios
   - Example: "What is FAB's loan-to-deposit ratio?"
   - Example: "Calculate Return on Assets for Q3 2024"
   - Requires: Ratio calculation agent

4. **temporal_comparison**: Compare across time periods
   - Example: "Compare Q3 2023 vs Q3 2024 performance"
   - Requires: Comparative RAG or calculation agent

5. **trend_analysis**: Analysis across multiple periods (3+)
   - Example: "Show revenue trend over last 6 quarters"
   - Requires: Trend analysis agent

6. **multi_hop**: Requires info from multiple sections/documents
   - Example: "What drove the change in net profit and how did management address it?"
   - Requires: Multi-step reasoning across documents

7. **risk_analysis**: Questions about risks, challenges, strategy
   - Example: "What are the top 3 risk factors?"
   - Requires: Risk analysis RAG

8. **out_of_scope**: Not related to FAB financial analysis
   - Example: "What's the weather today?"
   - Example: "Write me a poem"
   - Should be declined politely

IMPORTANT:
- Set requires_calculation=True for any query needing math
- Set requires_multi_documents=True for multi-hop queries
- Extract temporal_scope when time periods are mentioned
- Provide confidence score (0.0 to 1.0)
- Explain your reasoning

Examples:
Q: "What was FAB's net profit in Q3 2024?"
→ simple_lookup, no calculation, confidence: 0.95

Q: "Calculate the YoY change in deposits from Q2 2023 to Q2 2024"
→ calculation_required, needs calculation, temporal_comparison, confidence: 0.98

Q: "How has ROE trended over the last 6 quarters?"
→ trend_analysis, needs calculation, confidence: 0.90

Q: "What are the main risks and how is management addressing them?"
→ multi_hop + risk_analysis, no calculation, confidence: 0.85
"""
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("human", "Classify this query: {question}")
        ])
        
        structured_llm = self.classifier_llm.with_structured_output(QueryClassifier)
        return prompt | structured_llm
    
    async def classify_query_node(self, state: SharedState) -> SharedState:
        """
        Node to classify incoming queries
        """
        classifier = self._create_query_classifier()
        
        print(f"\n[Orchestrator] Classifying query: {state['question']}")
        
        classification = await classifier.ainvoke({"question": state["question"]})
        
        state['classification'] = {
            'query_type': classification.query_type,
            'requires_calculation': classification.requires_calculation,
            'requires_multi_documents': classification.requires_multi_documents,
            'temporal_scope': classification.temporal_scope,
            'confidence': classification.confidence,
            'reasoning': classification.reasoning
        }
        
        state['query_type'] = classification.query_type
        state['confidence'] = classification.confidence
        
        print(f"[Orchestrator] Classification: {classification.query_type} "
              f"(confidence: {classification.confidence:.2f})")
        print(f"[Orchestrator] Reasoning: {classification.reasoning}")
        
        return state
    
    async def handle_out_of_scope(self, state: SharedState) -> SharedState:
        """
        Handle out-of-scope queries
        """
        state['answer'] = (
            "I'm specialized in analyzing First Abu Dhabi Bank's financial statements "
            "and performance data. Your question appears to be outside my area of expertise. "
            "\n\nI can help you with:\n"
            "- Financial metrics and calculations (revenue, profit, ratios)\n"
            "- Year-over-year and quarter-over-quarter comparisons\n"
            "- Risk factor analysis\n"
            "- Trend analysis across multiple periods\n"
            "- Management commentary and strategic insights\n\n"
            "Could you please ask a question related to FAB's financial performance?"
        )
        state['agent_used'] = 'out_of_scope_handler'
        return state
    
    async def route_to_rag_agent(self, state: SharedState) -> SharedState:
        """
        Route to basic RAG agent for simple lookups
        """
        print(f"[Orchestrator] Routing to RAG Agent")
        
        result = await self.rag_agent.ainvoke({"question": state['question']})
        
        state['answer'] = result['agent_output']
        state['agent_used'] = 'rag_agent'
        
        return state
    
    async def route_to_calculation_agent(self, state: SharedState) -> SharedState:
        """
        Route to calculation agent for queries requiring math
        """
        print(f"[Orchestrator] Routing to Calculation Agent")
        
        result = await self.calculation_agent.ainvoke({"question": state['question']})
        
        state['answer'] = result['agent_output']
        state['agent_used'] = 'calculation_agent'
        
        return state
    
    async def route_to_ratio_agent(self, state: SharedState) -> SharedState:
        """
        Route to ratio calculation agent
        """
        print(f"[Orchestrator] Routing to Ratio Calculation Agent")
        
        result = await self.ratio_agent.ainvoke({"question": state['question']})
        
        state['answer'] = result['agent_output']
        state['agent_used'] = 'ratio_agent'
        
        return state
    
    async def route_to_trend_agent(self, state: SharedState) -> SharedState:
        """
        Route to trend analysis agent
        """
        print(f"[Orchestrator] Routing to Trend Analysis Agent")
        
        result = await self.trend_agent.ainvoke({"question": state['question']})
        
        state['answer'] = result['agent_output']
        state['agent_used'] = 'trend_agent'
        
        return state
    
    async def route_to_risk_agent(self, state: SharedState) -> SharedState:
        """
        Route to risk analysis agent
        """
        print(f"[Orchestrator] Routing to Risk Analysis Agent")
        
        result = await self.risk_agent.ainvoke({"question": state['question']})
        
        state['answer'] = result['agent_output']
        state['agent_used'] = 'risk_agent'
        
        return state
    
    async def route_to_comparative_agent(self, state: SharedState) -> SharedState:
        """
        Route to comparative analysis agent
        """
        print(f"[Orchestrator] Routing to Comparative Analysis Agent")
        
        result = await self.comparative_agent.ainvoke({"question": state['question']})
        
        state['answer'] = result['agent_output']
        state['agent_used'] = 'comparative_agent'
        
        return state
    
    def decide_routing(
        self, 
        state: SharedState
    ) -> Literal[
        "out_of_scope",
        "rag_agent",
        "calculation_agent",
        "ratio_agent",
        "trend_agent",
        "risk_agent",
        "comparative_agent"
    ]:
        """
        Decide which agent to route to based on classification
        """
        query_type = state['classification']['query_type']
        
        routing_map = {
            'out_of_scope': 'out_of_scope',
            'simple_lookup': 'rag_agent',
            'calculation_required': 'calculation_agent',
            'ratio_calculation': 'ratio_agent',
            'trend_analysis': 'trend_agent',
            'risk_analysis': 'risk_agent',
            'temporal_comparison': 'comparative_agent',
            'multi_hop': 'rag_agent',  # RAG can handle multi-hop
        }
        
        route = routing_map.get(query_type, 'rag_agent')
        
        print(f"[Orchestrator] Routing decision: {query_type} → {route}")
        
        return route
    
    def _create_workflow(self):
        """
        Create the main workflow graph
        """
        workflow = StateGraph(
            SharedState,
            input=InputState,
            output=OutputState
        )
        
        # Add nodes
        workflow.add_node('classify', self.classify_query_node)
        workflow.add_node('out_of_scope', self.handle_out_of_scope)
        workflow.add_node('rag_agent', self.route_to_rag_agent)
        workflow.add_node('calculation_agent', self.route_to_calculation_agent)
        workflow.add_node('ratio_agent', self.route_to_ratio_agent)
        workflow.add_node('trend_agent', self.route_to_trend_agent)
        workflow.add_node('risk_agent', self.route_to_risk_agent)
        workflow.add_node('comparative_agent', self.route_to_comparative_agent)
        
        # Set entry point
        workflow.set_entry_point('classify')
        
        # Add conditional routing from classifier
        workflow.add_conditional_edges(
            'classify',
            self.decide_routing,
            {
                "out_of_scope": "out_of_scope",
                "rag_agent": "rag_agent",
                "calculation_agent": "calculation_agent",
                "ratio_agent": "ratio_agent",
                "trend_agent": "trend_agent",
                "risk_agent": "risk_agent",
                "comparative_agent": "comparative_agent",
            }
        )
        
        # All agents end the workflow
        workflow.add_edge("out_of_scope", END)
        workflow.add_edge("rag_agent", END)
        workflow.add_edge("calculation_agent", END)
        workflow.add_edge("ratio_agent", END)
        workflow.add_edge("trend_agent", END)
        workflow.add_edge("risk_agent", END)
        workflow.add_edge("comparative_agent", END)
        
        return workflow.compile()
    
    async def analyze(self, question: str) -> dict:
        """
        Main entry point for financial analysis
        
        Args:
            question: User's financial analysis question
        
        Returns:
            Dictionary with answer and metadata
        """
        print(f"\n{'='*80}")
        print(f"Processing Query: {question}")
        print(f"{'='*80}")
        
        result = await self.workflow.ainvoke({"question": question})
        
        print(f"\n[Orchestrator] Analysis complete")
        print(f"Agent used: {result.get('agent_used', 'unknown')}")
        print(f"{'='*80}\n")
        
        return result


 
# CLI INTERFACE
 

async def interactive_mode():
    """
    Run orchestrator in interactive mode
    """
    print("\n" + "="*80)
    print("FAB Financial Analysis System - Interactive Mode")
    print("="*80)
    print("\nInitializing agents...")
    
    orchestrator = FABAnalysisOrchestrator()
    
    print("System ready!\n")
    print("Ask questions about FAB's financial performance (or 'quit' to exit)\n")
    
    while True:
        try:
            question = input("\nYour question: ").strip()
            
            if question.lower() in ['quit', 'exit', 'q']:
                print("\nGoodbye!")
                break
            
            if not question:
                continue
            
            result = await orchestrator.analyze(question)
            
            print(f"\n{'-'*80}")
            print(f"Answer:\n")
            print(result['answer'])
            print(f"\n{'-'*80}")
            print(f"Query Type: {result.get('query_type', 'N/A')}")
            print(f"Agent Used: {result.get('agent_used', 'N/A')}")
            print(f"Confidence: {result.get('confidence', 'N/A')}")
            
        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            print(f"\nError: {e}")


 
# BATCH PROCESSING
 

async def batch_process(questions: List[str]):
    """
    Process multiple questions in batch
    
    Args:
        questions: List of questions to process
    
    Returns:
        List of results
    """
    orchestrator = FABAnalysisOrchestrator()
    results = []
    
    for i, question in enumerate(questions, 1):
        print(f"\n[{i}/{len(questions)}] Processing: {question}")
        result = await orchestrator.analyze(question)
        results.append({
            'question': question,
            'answer': result['answer'],
            'query_type': result.get('query_type'),
            'agent_used': result.get('agent_used'),
            'confidence': result.get('confidence')
        })
    
    return results


 
# MAIN
 

if __name__ == "__main__":
    import asyncio
    import sys
    
    if len(sys.argv) > 1:
        # Batch mode with questions from command line
        questions = sys.argv[1:]
        results = asyncio.run(batch_process(questions))
        
        print("\n\n" + "="*80)
        print("BATCH PROCESSING RESULTS")
        print("="*80)
        
        for i, result in enumerate(results, 1):
            print(f"\n{i}. {result['question']}")
            print(f"   Answer: {result['answer'][:200]}...")
            print(f"   Agent: {result['agent_used']}")
    else:
        # Interactive mode
        asyncio.run(interactive_mode())
