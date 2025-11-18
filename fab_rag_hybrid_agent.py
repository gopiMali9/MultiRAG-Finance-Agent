"""
RAG Agent for FAB Financial Analysis System
Specializes in document retrieval and synthesis
"""

from typing import Annotated, List, TypedDict, Optional
from operator import add

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, START, StateGraph

from fab_config import RAG_MODEL, RAG_TEMPERATURE
from fab_retriever_bm25 import HybridRetriever, format_retrieved_docs, create_citation


 
# STATE DEFINITIONS
 

class InputState(TypedDict):
    question: str


class OutputState(TypedDict):
    agent_output: str
    citations: List[str]


class OverallState(InputState, OutputState):
    retrieved_docs: Optional[List]
    messages: Annotated[List[BaseMessage], add]


 
# RAG AGENT
 

def create_rag_agent():
    """
    Create RAG agent for document-based financial analysis
    
    This agent specializes in:
    - Retrieving relevant financial documents
    - Synthesizing information from multiple sources
    - Providing contextual explanations
    - Handling qualitative analysis (risks, management commentary)
    """
    
    # Initialize model and hybrid retriever
    model = ChatOpenAI(model=RAG_MODEL, temperature=RAG_TEMPERATURE)
    retriever = HybridRetriever(use_reranking=True)
    
    async def retrieve_and_synthesize(state: OverallState) -> OverallState:
        """
        Main RAG node: retrieve documents and synthesize answer
        """
        question = state['question']
        
        print(f"\n[RAG Agent] Processing question: {question}")
        
        # Smart retrieval with automatic temporal filtering (hybrid search)
        documents = retriever.smart_retrieve(question, k=5, use_hybrid=True)
        state['retrieved_docs'] = documents
        
        print(f"[RAG Agent] Retrieved {len(documents)} documents")
        
        # Format documents for context
        context = format_retrieved_docs(documents, include_metadata=True)
        
        # Create citations
        citations = [create_citation(doc) for doc in documents]
        state['citations'] = citations
        
        # System prompt for RAG synthesis
        system_prompt = SystemMessage(content="""
You are a financial document analyst for First Abu Dhabi Bank (FAB).

Your role is to:
1. Analyze retrieved financial documents carefully
2. Extract relevant information to answer the user's question
3. Synthesize information from multiple sources if needed
4. Provide clear, accurate answers with proper citations
5. Highlight any uncertainties or data gaps

CRITICAL RULES:
- Only use information from the retrieved documents
- Never fabricate numbers or facts
- Always cite your sources using the format: [Document X, Section, Page]
- If information is not in the documents, explicitly state what's missing
- For qualitative questions (risks, strategy, management commentary), provide comprehensive summaries
- Maintain professional, precise financial terminology

When citing:
- Reference specific documents: "According to Q3 2024 Financial Statement (Page 5)..."
- For multiple sources: "As noted in both Q2 and Q3 2024 reports..."
- Be specific: Don't just say "the document states" - specify which document

If the question cannot be answered from retrieved documents:
- Clearly state what information is missing
- Suggest what additional data would be needed
""")
        
        # Create prompt with context
        prompt = ChatPromptTemplate.from_messages([
            system_prompt,
            ("human", """
Question: {question}

Retrieved Documents:
{context}

Please provide a comprehensive answer based on the retrieved documents. Remember to:
1. Answer the question directly
2. Cite specific documents and sections
3. Highlight any gaps or uncertainties
4. Use precise financial terminology

Answer:
""")
        ])
        
        # Generate response
        rag_chain = prompt | model
        generation = await rag_chain.ainvoke({
            "question": question,
            "context": context
        })
        
        state['agent_output'] = generation.content
        state["messages"] = [HumanMessage(content=question)] + [generation]
        
        print(f"[RAG Agent] Generated response ({len(generation.content)} chars)")
        
        return state
    
    async def verify_citations(state: OverallState) -> OverallState:
        """
        Optional verification node to ensure citations are present
        """
        output = state.get('agent_output', '')
        
        # Simple check: does output mention sources?
        has_citations = any([
            'according to' in output.lower(),
            'source:' in output.lower(),
            'page' in output.lower(),
            '[' in output and ']' in output
        ])
        
        if not has_citations and state.get('retrieved_docs'):
            # Add reminder about citations
            state['agent_output'] = (
                output + 
                "\n\n[Note: Please refer to retrieved documents for verification]"
            )
        
        return state
    
    # Build graph
    graph = StateGraph(
        state_schema=OverallState,
        input_schema=InputState,
        output_schema=OutputState
    )
    
    # Add nodes
    graph.add_node("retrieve_and_synthesize", retrieve_and_synthesize)
    graph.add_node("verify_citations", verify_citations)
    
    # Add edges
    graph.add_edge(START, "retrieve_and_synthesize")
    graph.add_edge("retrieve_and_synthesize", "verify_citations")
    graph.add_edge("verify_citations", END)
    
    return graph.compile()


 
# SPECIALIZED RAG VARIANTS
 

def create_risk_analysis_rag():
    """
    Specialized RAG for risk factor analysis
    """
    model = ChatOpenAI(model=RAG_MODEL, temperature=RAG_TEMPERATURE)
    retriever = HybridRetriever(use_reranking=True)
    
    async def analyze_risks(state: OverallState) -> OverallState:
        question = state['question']
        
        # Retrieve with filters for risk sections (hybrid search)
        # Note: HybridRetriever uses filters for Pinecone, BM25 will still search all docs
        filters = {
            "$or": [
                {"section": "risk_factors"},
                {"section": "management_discussion"}
            ]
        }
        documents = retriever.retrieve(question, top_k=5, filters=filters, use_hybrid=True)
        
        state['retrieved_docs'] = documents
        context = format_retrieved_docs(documents)
        
        system_prompt = SystemMessage(content="""
You are a risk analysis specialist for FAB.

Focus on:
1. Identifying key risk factors mentioned in reports
2. Assessing risk severity and likelihood
3. Understanding management's risk mitigation strategies
4. Tracking how risks evolve over time

Provide structured risk analysis with:
- Risk category (credit, market, operational, regulatory)
- Description and potential impact
- Management's response
- Changes from previous periods
""")
        
        prompt = ChatPromptTemplate.from_messages([
            system_prompt,
            ("human", "Question: {question}\n\nDocuments:\n{context}\n\nRisk Analysis:")
        ])
        
        chain = prompt | model
        generation = await chain.ainvoke({
            "question": question,
            "context": context
        })
        
        state['agent_output'] = generation.content
        state["messages"] = [HumanMessage(content=question)] + [generation]
        
        return state
    
    graph = StateGraph(state_schema=OverallState, input_schema=InputState, output_schema=OutputState)
    graph.add_node("analyze_risks", analyze_risks)
    graph.add_edge(START, "analyze_risks")
    graph.add_edge("analyze_risks", END)
    
    return graph.compile()


def create_comparative_rag():
    """
    Specialized RAG for comparative analysis across periods
    """
    model = ChatOpenAI(model=RAG_MODEL, temperature=RAG_TEMPERATURE)
    retriever = HybridRetriever(use_reranking=True)
    
    async def compare_periods(state: OverallState) -> OverallState:
        question = state['question']
        
        # Retrieve documents using smart_retrieve which handles temporal filtering automatically
        # smart_retrieve automatically detects quarters/years from the query
        documents = retriever.smart_retrieve(question, k=5, use_hybrid=True)
        
        state['retrieved_docs'] = documents
        context = format_retrieved_docs(documents)
        
        system_prompt = SystemMessage(content="""
You are a comparative analysis specialist for FAB.

For comparative questions:
1. Clearly identify the time periods being compared
2. Extract relevant metrics for each period
3. Calculate or note the differences
4. Provide business context for changes
5. Highlight trends or patterns

Structure your comparison as:
- Period 1: [values and context]
- Period 2: [values and context]
- Change: [absolute and percentage change]
- Analysis: [business interpretation]
""")
        
        prompt = ChatPromptTemplate.from_messages([
            system_prompt,
            ("human", "Question: {question}\n\nDocuments:\n{context}\n\nComparative Analysis:")
        ])
        
        chain = prompt | model
        generation = await chain.ainvoke({
            "question": question,
            "context": context
        })
        
        state['agent_output'] = generation.content
        state["messages"] = [HumanMessage(content=question)] + [generation]
        
        return state
    
    graph = StateGraph(state_schema=OverallState, input_schema=InputState, output_schema=OutputState)
    graph.add_node("compare_periods", compare_periods)
    graph.add_edge(START, "compare_periods")
    graph.add_edge("compare_periods", END)
    
    return graph.compile()


 
# TESTING
 

if __name__ == "__main__":
    import asyncio
    
    async def test_rag_agent():
        """Test RAG agent with sample queries"""
        
        rag_agent = create_rag_agent()
        
        test_queries = [
            "What was FAB's total revenue in Q3 2024?",
            # "What are the main risk factors mentioned in the latest report?",
            # "How has FAB's loan portfolio composition changed over the last year?"
        ]
        
        for query in test_queries:
            print(f"\n{'='*80}")
            print(f"Query: {query}")
            print(f"{'='*80}")
            
            result = await rag_agent.ainvoke({"question": query})
            
            print(f"\nAnswer:\n{result['agent_output']}")
            
            if result.get('citations'):
                print(f"\nCitations:")
                for citation in result['citations']:
                    print(f"  - {citation}")
    
    # Run test
    asyncio.run(test_rag_agent())
