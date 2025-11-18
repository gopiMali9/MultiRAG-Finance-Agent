"""
Financial calculation tools for FAB Multi-Agent System
"""

from langchain_core.tools import tool
from typing import List, Dict, Optional
import json

 
# FINANCIAL CALCULATION TOOLS
 

@tool
def calculate_percentage_change(old_value: float, new_value: float, metric_name: str = "value") -> str:
    """
    Calculate percentage change between two values.
    
    Args:
        old_value: The original/earlier value (e.g., Q3 2023 Net Profit)
        new_value: The new/later value (e.g., Q3 2024 Net Profit)
        metric_name: Name of the metric being calculated (e.g., "Net Profit")
    
    Returns:
        JSON string with detailed calculation results
    
    Example:
        calculate_percentage_change(3000000000, 3450000000, "Net Profit")
        Returns info about 15% increase
    """
    if old_value == 0:
        return json.dumps({
            "error": "Cannot calculate percentage change with zero as old_value",
            "absolute_change": new_value - old_value,
            "metric_name": metric_name
        })
    
    absolute_change = new_value - old_value
    percentage_change = ((new_value - old_value) / abs(old_value)) * 100
    
    result = {
        "metric_name": metric_name,
        "old_value": old_value,
        "new_value": new_value,
        "absolute_change": round(absolute_change, 2),
        "percentage_change": round(percentage_change, 2),
        "direction": "increased" if percentage_change > 0 else "decreased" if percentage_change < 0 else "unchanged",
        "interpretation": f"{metric_name} {'increased' if percentage_change > 0 else 'decreased'} by {abs(round(percentage_change, 2))}% from {old_value:,.0f} to {new_value:,.0f}"
    }
    
    return json.dumps(result, indent=2)


@tool
def calculate_financial_ratio(numerator: float, denominator: float, ratio_name: str) -> str:
    """
    Calculate a financial ratio.
    
    Args:
        numerator: Top part of ratio (e.g., Net Income for ROE)
        denominator: Bottom part of ratio (e.g., Shareholder Equity for ROE)
        ratio_name: Name of the ratio - must be one of: 'ROE', 'ROA', 'Loan-to-Deposit', 
                   'Cost-to-Income', 'Net Interest Margin', 'Capital Adequacy'
    
    Returns:
        JSON string with ratio calculation and interpretation
    
    Example:
        calculate_financial_ratio(3200000000, 20500000000, "ROE")
        Returns ROE of 15.61%
    """
    if denominator == 0:
        return json.dumps({
            "error": f"Cannot calculate {ratio_name} with zero denominator",
            "ratio_name": ratio_name
        })
    
    # Define which ratios should be expressed as percentages
    percentage_ratios = ['ROE', 'ROA', 'Cost-to-Income', 'Net Interest Margin', 'Capital Adequacy']
    
    if ratio_name in percentage_ratios:
        ratio_value = (numerator / denominator) * 100
        formatted_value = f"{round(ratio_value, 2)}%"
    else:
        ratio_value = numerator / denominator
        formatted_value = f"{round(ratio_value, 2)}"
    
    # Provide interpretation guidelines
    interpretation = _interpret_ratio(ratio_name, ratio_value)
    
    result = {
        "ratio_name": ratio_name,
        "numerator": numerator,
        "denominator": denominator,
        "ratio_value": round(ratio_value, 4),
        "formatted": formatted_value,
        "calculation": f"{numerator:,.0f} ÷ {denominator:,.0f} = {formatted_value}",
        "interpretation": interpretation
    }
    
    return json.dumps(result, indent=2)


def _interpret_ratio(ratio_name: str, value: float) -> str:
    """Provide interpretation for common financial ratios"""
    
    interpretations = {
        "ROE": "Return on Equity measures profitability relative to shareholder equity. "
               f"At {value:.2f}%, this is considered "
               f"{'strong' if value > 15 else 'moderate' if value > 10 else 'weak'} for banking sector.",
        
        "ROA": "Return on Assets measures how efficiently assets generate profit. "
               f"At {value:.2f}%, this is considered "
               f"{'strong' if value > 1.5 else 'moderate' if value > 1.0 else 'needs improvement'} for banks.",
        
        "Loan-to-Deposit": f"Loan-to-Deposit ratio of {value:.2f} indicates "
                          f"{'aggressive lending' if value > 0.9 else 'balanced' if value > 0.7 else 'conservative'} strategy. "
                          "Typical range for healthy banks is 70-90%.",
        
        "Cost-to-Income": f"Cost-to-Income ratio of {value:.2f}% shows operational efficiency. "
                         f"This is considered {'excellent' if value < 40 else 'good' if value < 50 else 'needs improvement'}. "
                         "Lower is better.",
        
        "Net Interest Margin": f"Net Interest Margin of {value:.2f}% indicates "
                              f"{'strong' if value > 3 else 'moderate' if value > 2 else 'low'} interest earning capability.",
        
        "Capital Adequacy": f"Capital Adequacy Ratio of {value:.2f}% indicates capital strength. "
                           f"This is {'well above' if value > 13 else 'above' if value > 10.5 else 'near'} regulatory minimum (10.5%)."
    }
    
    return interpretations.get(ratio_name, f"{ratio_name} value: {value:.2f}")


@tool
def calculate_growth_rate(values: str, periods: str) -> str:
    """
    Calculate growth rate across multiple periods.
    
    Args:
        values: JSON string of list of values in chronological order 
                Example: "[3000000000, 3100000000, 3200000000, 3450000000]"
        periods: JSON string of list of period labels 
                Example: "['Q1 2023', 'Q2 2023', 'Q3 2023', 'Q4 2023']"
    
    Returns:
        JSON string with period-over-period growth rates and trend analysis
    
    Example:
        calculate_growth_rate(
            "[3000, 3100, 3200, 3450]",
            "['Q1 2023', 'Q2 2023', 'Q3 2023', 'Q4 2023']"
        )
    """
    try:
        values_list = json.loads(values)
        periods_list = json.loads(periods)
    except json.JSONDecodeError:
        return json.dumps({"error": "Invalid JSON format for values or periods"})
    
    if len(values_list) != len(periods_list) or len(values_list) < 2:
        return json.dumps({
            "error": "Need at least 2 values with corresponding periods",
            "received_values": len(values_list),
            "received_periods": len(periods_list)
        })
    
    growth_rates = []
    for i in range(1, len(values_list)):
        if values_list[i-1] == 0:
            growth_rates.append({
                "from_period": periods_list[i-1],
                "to_period": periods_list[i],
                "growth_rate": "N/A (division by zero)"
            })
        else:
            rate = ((values_list[i] - values_list[i-1]) / abs(values_list[i-1])) * 100
            growth_rates.append({
                "from_period": periods_list[i-1],
                "to_period": periods_list[i],
                "from_value": values_list[i-1],
                "to_value": values_list[i],
                "absolute_change": values_list[i] - values_list[i-1],
                "growth_rate_percent": round(rate, 2)
            })
    
    # Calculate average growth rate
    valid_rates = [g["growth_rate_percent"] for g in growth_rates 
                   if isinstance(g.get("growth_rate_percent"), (int, float))]
    avg_growth = sum(valid_rates) / len(valid_rates) if valid_rates else 0
    
    # Identify best and worst periods
    if valid_rates:
        best_period = max(growth_rates, key=lambda x: x.get("growth_rate_percent", float('-inf')))
        worst_period = min(growth_rates, key=lambda x: x.get("growth_rate_percent", float('inf')))
    else:
        best_period = worst_period = None
    
    result = {
        "periods_analyzed": len(values_list),
        "growth_rates": growth_rates,
        "average_growth_rate": round(avg_growth, 2),
        "best_performing_period": {
            "period": f"{best_period['from_period']} to {best_period['to_period']}",
            "growth_rate": best_period.get("growth_rate_percent")
        } if best_period else None,
        "worst_performing_period": {
            "period": f"{worst_period['from_period']} to {worst_period['to_period']}",
            "growth_rate": worst_period.get("growth_rate_percent")
        } if worst_period else None,
        "trend": "upward" if avg_growth > 0 else "downward" if avg_growth < 0 else "flat"
    }
    
    return json.dumps(result, indent=2)


@tool
def compare_values(value1: float, value2: float, metric_name: str, period1: str, period2: str) -> str:
    """
    Compare two values and provide detailed interpretation.
    
    Args:
        value1: First value to compare
        value2: Second value to compare
        metric_name: Name of the metric (e.g., "Total Loans", "Deposits")
        period1: Label for first period (e.g., "Q4 2022")
        period2: Label for second period (e.g., "Q4 2023")
    
    Returns:
        JSON string with comparison results and interpretation
    
    Example:
        compare_values(150000000000, 165000000000, "Total Loans", "Q4 2022", "Q4 2023")
    """
    difference = value2 - value1
    percentage_diff = (difference / abs(value1)) * 100 if value1 != 0 else None
    
    result = {
        "metric_name": metric_name,
        "comparison": {
            "period1": period1,
            "value1": value1,
            "period2": period2,
            "value2": value2
        },
        "difference": {
            "absolute": round(difference, 2),
            "percentage": round(percentage_diff, 2) if percentage_diff is not None else "N/A"
        },
        "direction": "increased" if value2 > value1 else "decreased" if value2 < value1 else "unchanged",
        "interpretation": (
            f"{metric_name} {'increased' if value2 > value1 else 'decreased'} "
            f"from {value1:,.0f} ({period1}) to {value2:,.0f} ({period2}), "
            f"representing a change of {abs(round(percentage_diff, 2)) if percentage_diff else 'N/A'}%"
        )
    }
    
    return json.dumps(result, indent=2)


@tool
def calculate_compound_growth_rate(initial_value: float, final_value: float, num_periods: int) -> str:
    """
    Calculate Compound Annual Growth Rate (CAGR) or Compound Quarterly Growth Rate.
    
    Args:
        initial_value: Starting value
        final_value: Ending value
        num_periods: Number of periods (years or quarters)
    
    Returns:
        JSON string with CAGR calculation
    
    Example:
        calculate_compound_growth_rate(3000000000, 3900000000, 4)
        Calculates CAGR over 4 periods
    """
    if initial_value <= 0:
        return json.dumps({"error": "Initial value must be positive for CAGR calculation"})
    
    if num_periods <= 0:
        return json.dumps({"error": "Number of periods must be positive"})
    
    cagr = (((final_value / initial_value) ** (1 / num_periods)) - 1) * 100
    
    result = {
        "initial_value": initial_value,
        "final_value": final_value,
        "num_periods": num_periods,
        "cagr_percent": round(cagr, 2),
        "interpretation": f"Compound growth rate of {round(cagr, 2)}% over {num_periods} periods",
        "formula": f"((final_value / initial_value) ^ (1 / num_periods)) - 1"
    }
    
    return json.dumps(result, indent=2)


 
# TOOL REGISTRY
 

def get_all_calculation_tools():
    """Return list of all calculation tools for agent binding"""
    return [
        calculate_percentage_change,
        calculate_financial_ratio,
        calculate_growth_rate,
        compare_values,
        calculate_compound_growth_rate
    ]


 
# TOOL DESCRIPTIONS FOR AGENT
 

TOOL_USAGE_GUIDE = """
Available Financial Calculation Tools:

1. calculate_percentage_change(old_value, new_value, metric_name)
   - Use for: YoY comparisons, QoQ growth calculations
   - Example: "Calculate Net Profit change from Q3 2023 to Q3 2024"

2. calculate_financial_ratio(numerator, denominator, ratio_name)
   - Use for: ROE, ROA, Loan-to-Deposit ratios
   - Supported ratios: 'ROE', 'ROA', 'Loan-to-Deposit', 'Cost-to-Income', 
                       'Net Interest Margin', 'Capital Adequacy'
   - Example: "Calculate ROE for Q2 2024"

3. calculate_growth_rate(values, periods)
   - Use for: Multi-period trend analysis
   - Requires: JSON arrays of values and period labels
   - Example: "Show revenue growth over last 6 quarters"

4. compare_values(value1, value2, metric_name, period1, period2)
   - Use for: Side-by-side comparisons
   - Example: "Compare deposits in Q4 2022 vs Q4 2023"

5. calculate_compound_growth_rate(initial_value, final_value, num_periods)
   - Use for: CAGR calculations
   - Example: "Calculate CAGR for net profit over 3 years"

IMPORTANT: 
- Always extract exact numbers from retrieved documents first
- Never invent or estimate financial figures
- Show your calculation steps for verification
- Cite the source document for each number used
"""
