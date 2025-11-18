"""
Financial Calculation Agent for FAB Multi-Agent System
Specializes in extracting financial data and performing calculations
"""

from typing import Annotated, List, TypedDict, Optional, Literal
from operator import add
import json

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from fab_config import PRIMARY_MODEL, PRIMARY_TEMPERATURE
from fab_retriever_bm25 import HybridRetriever, format_retrieved_docs
from fab_tools import get_all_calculation_tools, TOOL_USAGE_GUIDE


 
# STATE DEFINITIONS
 

class InputState(TypedDict):
    question: str


class OutputState(TypedDict):
    agent_output: str
    calculation_results: Optional[dict]
    extracted_data: Optional[dict]


class OverallState(InputState, OutputState):
    messages: Annotated[List[BaseMessage], add]
    retrieved_docs: Optional[List]
    tool_calls_made: List[str]


 
# FINANCIAL CALCULATION AGENT
 

def create_financial_calculation_agent():
    """
    Create financial calculation agent
    
    This agent specializes in:
    - Extracting precise financial figures from documents
    - Performing calculations using tool suite
    - Multi-hop reasoning with numerical data
    - Temporal comparisons with calculations
    """
    
    # Get all calculation tools
    tools = get_all_calculation_tools()
    
    # Initialize model with tool binding
    model = ChatOpenAI(
        model=PRIMARY_MODEL,
        temperature=PRIMARY_TEMPERATURE
    ).bind_tools(tools)
    
    # Initialize hybrid retriever
    retriever = HybridRetriever(use_reranking=False)
    
    async def extract_and_calculate(state: OverallState) -> OverallState:
        """
        Main calculation node: retrieve data, extract numbers, calculate
        """
        local_messages = state.get("messages", [])
        
        if not local_messages:
            question = state['question']
            local_messages.append(HumanMessage(content=question))
            
            # Retrieve relevant documents using hybrid search
            print(f"\n[Calculation Agent] Processing question: {question}")
            documents = retriever.smart_retrieve(question, k=5, use_hybrid=True)
            state['retrieved_docs'] = documents
            print(f"[Calculation Agent] Retrieved {len(documents)} documents")
            
            # Add document context to first message
            doc_context = format_retrieved_docs(documents, include_metadata=True)
            enhanced_question = f"{question}\n\nRetrieved Financial Documents:\n{doc_context}"
            local_messages[0] = HumanMessage(content=enhanced_question)
        
        # System prompt for calculation agent
        system_message = SystemMessage(content=f"""
You are a financial data extraction and calculation specialist for First Abu Dhabi Bank (FAB).

Your responsibilities:
1. **Extract precise financial figures** from the retrieved documents
2. **Identify the correct time periods** (quarters/years) for comparison
3. **Use calculation tools** for all mathematical operations
4. **Always cite sources** with document name, section, and page number
5. **Never fabricate numbers** - only use data from retrieved documents
6. **Show calculation steps** for transparency and verification

EXTRACTION GUIDELINES:
- Look for exact numbers in financial statements
- Pay attention to units (AED millions, billions, thousands)
- Verify the time period (Q1 2024, FY 2023, etc.)
- Note the statement section (Income Statement, Balance Sheet, etc.)

CALCULATION WORKFLOW:
Step 1: Extract required values from documents
Step 2: Verify you have all needed data points
Step 3: Call appropriate calculation tool(s)
Step 4: Interpret results in business context
Step 5: Cite all sources used

{TOOL_USAGE_GUIDE}

CRITICAL RULES:
- Extract numbers EXACTLY as they appear in documents
- Always cite: [Document Name, Section, Page X]
- If data is missing, explicitly state what's unavailable
- Use tools for ALL calculations (never do math yourself)
- Verify units and convert if necessary (millions to billions, etc.)

Example workflow for "Calculate YoY change in Net Profit Q3 2023 vs Q3 2024":
1. Extract Net Profit Q3 2023 from retrieved docs → AED 3.0B [Q3_2023_Stmt, Page 3]
2. Extract Net Profit Q3 2024 from retrieved docs → AED 3.45B [Q3_2024_Stmt, Page 3]
3. Call calculate_percentage_change(3000000000, 3450000000, "Net Profit")
4. Interpret: "Net Profit increased by 15% YoY..."

Always think step-by-step and show your work!
""")
        
        # Invoke model
        response = await model.ainvoke([system_message] + local_messages)
        
        state["agent_output"] = response.content
        state["messages"] = local_messages + [response]
        
        # Track tool calls
        if hasattr(response, 'tool_calls') and response.tool_calls:
            tool_names = [tc.get('name', 'unknown') for tc in response.tool_calls]
            state['tool_calls_made'] = state.get('tool_calls_made', []) + tool_names
            print(f"[Calculation Agent] Called tools: {tool_names}")
        
        return state
    
    def should_continue(state: OverallState) -> Literal["tools", "verify", END]:
        """
        Decide next step based on last message
        """
        last_message = state["messages"][-1]
        
        # If there are tool calls, execute them
        if getattr(last_message, "tool_calls", None):
            return "tools"
        
        # If we've made tool calls, verify the results
        if state.get('tool_calls_made'):
            return "verify"
        
        return END
    
    async def verify_results(state: OverallState) -> OverallState:
        """
        Verification node to check calculation results
        """
        # Simple verification: ensure output mentions the tools used
        output = state.get('agent_output', '')
        tools_used = state.get('tool_calls_made', [])
        
        if tools_used:
            # Check if output mentions calculation results
            has_results = any([
                'calculated' in output.lower(),
                'result' in output.lower(),
                '%' in output,
                'growth' in output.lower()
            ])
            
            if not has_results:
                state['agent_output'] = (
                    output + 
                    "\n\n[Verification Note: Tools were called but results not fully explained. "
                    f"Tools used: {', '.join(tools_used)}]"
                )
        
        return state
    
    # Build graph
    graph = StateGraph(
        state_schema=OverallState,
        input_schema=InputState,
        output_schema=OutputState
    )
    
    # Add nodes
    graph.add_node("extract_and_calculate", extract_and_calculate)
    graph.add_node("tools", ToolNode(tools))
    graph.add_node("verify", verify_results)
    
    # Add edges
    graph.add_edge(START, "extract_and_calculate")
    graph.add_conditional_edges("extract_and_calculate", should_continue)
    graph.add_edge("tools", "extract_and_calculate")  # Loop back after tool execution
    graph.add_edge("verify", END)
    
    return graph.compile()


 
# SPECIALIZED CALCULATION AGENTS
 

def create_ratio_calculation_agent():
    """
    Specialized agent for financial ratio calculations
    """
    tools = get_all_calculation_tools()
    model = ChatOpenAI(model=PRIMARY_MODEL, temperature=0).bind_tools(tools)
    retriever = HybridRetriever(use_reranking=False)
    
    async def calculate_ratios(state: OverallState) -> OverallState:
        question = state['question']
        
        # Retrieve balance sheet and income statement data using filters
        filters = {
            "$or": [
                {"section": "balance_sheet"},
                {"section": "income_statement"},
                {"section": "key_metrics"}
            ]
        }
        documents = retriever.retrieve(question, top_k=5, filters=filters, use_hybrid=True)
        
        state['retrieved_docs'] = documents
        doc_context = format_retrieved_docs(documents)
        
        system_prompt = SystemMessage(content=f"""
You are a financial ratio calculation specialist.

For ratio calculations:
1. Identify the ratio type (ROE, ROA, Loan-to-Deposit, etc.)
2. Extract numerator and denominator from financial statements
3. Use calculate_financial_ratio tool
4. Provide interpretation based on banking industry standards

Common ratios:
- ROE = Net Income / Shareholder Equity (expressed as %)
- ROA = Net Income / Total Assets (expressed as %)
- Loan-to-Deposit = Total Loans / Total Deposits (expressed as ratio)
- Cost-to-Income = Operating Expenses / Operating Income (expressed as %)

{TOOL_USAGE_GUIDE}
""")
        
        enhanced_message = HumanMessage(
            content=f"{question}\n\nFinancial Data:\n{doc_context}"
        )
        
        response = await model.ainvoke([system_prompt, enhanced_message])
        
        state['agent_output'] = response.content
        state['messages'] = [enhanced_message, response]
        
        return state
    
    def route_after_calc(state: OverallState) -> Literal["tools", END]:
        last_message = state["messages"][-1]
        if getattr(last_message, "tool_calls", None):
            return "tools"
        return END
    
    graph = StateGraph(state_schema=OverallState, input_schema=InputState, output_schema=OutputState)
    graph.add_node("calculate_ratios", calculate_ratios)
    graph.add_node("tools", ToolNode(tools))
    graph.add_edge(START, "calculate_ratios")
    graph.add_conditional_edges("calculate_ratios", route_after_calc)
    graph.add_edge("tools", "calculate_ratios")
    
    return graph.compile()


def create_trend_analysis_agent():
    """
    Specialized agent for multi-period trend analysis
    """
    tools = get_all_calculation_tools()
    model = ChatOpenAI(model=PRIMARY_MODEL, temperature=0).bind_tools(tools)
    retriever = HybridRetriever(use_reranking=False)
    
    async def analyze_trends(state: OverallState) -> OverallState:
        question = state['question']
        
        # Retrieve using smart_retrieve which handles temporal filtering automatically
        # smart_retrieve automatically detects quarters/years from the query
        documents = retriever.smart_retrieve(question, k=5, use_hybrid=True)
        
        state['retrieved_docs'] = documents
        doc_context = format_retrieved_docs(documents)
        
        system_prompt = SystemMessage(content=f"""
You are a trend analysis specialist for FAB.

For trend analysis:
1. Extract values across multiple periods in chronological order
2. Use calculate_growth_rate tool for period-over-period analysis
3. Identify best and worst performing periods
4. Calculate average growth rate
5. Provide business interpretation of trends

Workflow:
1. Extract metric values for each period
2. Organize in chronological order
3. Format as JSON arrays for calculate_growth_rate tool
4. Analyze results and identify patterns

{TOOL_USAGE_GUIDE}
""")
        
        enhanced_message = HumanMessage(
            content=f"{question}\n\nMulti-Period Data:\n{doc_context}"
        )
        
        response = await model.ainvoke([system_prompt, enhanced_message])
        
        state['agent_output'] = response.content
        state['messages'] = [enhanced_message, response]
        
        return state
    
    def route_after_trend(state: OverallState) -> Literal["tools", END]:
        last_message = state["messages"][-1]
        if getattr(last_message, "tool_calls", None):
            return "tools"
        return END
    
    graph = StateGraph(state_schema=OverallState, input_schema=InputState, output_schema=OutputState)
    graph.add_node("analyze_trends", analyze_trends)
    graph.add_node("tools", ToolNode(tools))
    graph.add_edge(START, "analyze_trends")
    graph.add_conditional_edges("analyze_trends", route_after_trend)
    graph.add_edge("tools", "analyze_trends")
    
    return graph.compile()


 
# TESTING
 

if __name__ == "__main__":
    import asyncio
    
    async def test_calculation_agent():
        """Test calculation agent with sample queries"""
        
        calc_agent = create_financial_calculation_agent()
        
        test_queries = [
            "Calculate the year-over-year percentage change in Net Profit between Q3 2023 and Q3 2024",
            # "What was FAB's Return on Equity for Q2 2024?",
            # "Compare the loan-to-deposit ratio between Q4 2022 and Q4 2023"
        ]
        
        for query in test_queries:
            print(f"\n{'='*80}")
            print(f"Query: {query}")
            print(f"{'='*80}")
            
            try:
                result = await calc_agent.ainvoke({"question": query})
                
                print(f"\nAnswer:\n{result['agent_output']}")
                
                if result.get('tool_calls_made'):
                    print(f"\nTools Used: {', '.join(result['tool_calls_made'])}")
                
            except Exception as e:
                print(f"Error: {e}")
    
    # Run test
    asyncio.run(test_calculation_agent())
