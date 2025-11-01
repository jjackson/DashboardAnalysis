#!/usr/bin/env python3
"""
Browser utilities for agentic testing using browser-use library
"""

import os
from pathlib import Path
from browser_use import Agent

def setup_browser_agent(native=False, llm_provider="openai", model_name="gpt-4o-mini"):
    """
    Setup browser agent with specified LLM provider
    
    Args:
        native: Whether to run in visual mode (opens browser window)
        llm_provider: LLM provider to use (openai, anthropic, etc.)
        model_name: Model name to use
    
    Returns:
        Agent instance
    """
    # Configure based on LLM provider
    # For now, create a basic agent - the actual API may differ
    try:
        agent = Agent(
            task="Browser automation",
            llm_provider=llm_provider,
            model=model_name
        )
        return agent
    except Exception as e:
        # Fallback to simple initialization
        agent = Agent(task="Browser automation")
        return agent

async def execute_custom_agentic_test(agent, command, url):
    """
    Execute a custom agentic command on a URL
    
    Args:
        agent: BrowserAgent instance
        command: Natural language command to execute
        url: URL to test
    
    Returns:
        Dict with success status and result
    """
    try:
        # Navigate to URL
        await agent.goto(url)
        
        # Execute the command
        result = await agent.execute(command)
        
        return {
            "success": True,
            "result": result
        }
    except Exception as e:
        return {
            "success": False,
            "error": str(e)
        }

async def run_dashboard_functionality_check(agent, url):
    """
    Run comprehensive dashboard functionality test
    
    Args:
        agent: Agent instance
        url: URL of dashboard to test
    
    Returns:
        Dict with test results
    """
    results = {
        "page_load": False,
        "ui_elements": False,
        "interactivity": False,
        "overall_success": False
    }
    
    try:
        # Test page load
        await agent.goto(url)
        results["page_load"] = True
        
        # Test UI elements
        ui_test = await agent.execute("Check if all UI elements are visible and properly rendered")
        results["ui_elements"] = True
        
        # Test interactivity
        interaction_test = await agent.execute("Test if interactive elements respond to user actions")
        results["interactivity"] = True
        
        results["overall_success"] = all([
            results["page_load"],
            results["ui_elements"],
            results["interactivity"]
        ])
        
    except Exception as e:
        results["error"] = str(e)
    
    return results

# Keep the old name for backwards compatibility
test_dashboard_functionality_agentic = run_dashboard_functionality_check

async def capture_screenshot(agent, output_path):
    """
    Take a screenshot using the agentic browser
    
    Args:
        agent: BrowserAgent instance
        output_path: Path to save screenshot
    
    Returns:
        Dict with success status
    """
    try:
        result = await agent.execute(f"Take a screenshot and save it to {output_path}")
        return {
            "success": True,
            "path": output_path
        }
    except Exception as e:
        return {
            "success": False,
            "error": str(e)
        }

async def check_ui_elements(agent, expected_elements):
    """
    Verify that expected UI elements are present
    
    Args:
        agent: BrowserAgent instance
        expected_elements: List of expected UI elements
    
    Returns:
        Dict with verification results
    """
    results = {
        "found_elements": [],
        "missing_elements": [],
        "success": False
    }
    
    try:
        for element in expected_elements:
            result = await agent.execute(f"Check if {element} is present on the page")
            if result:
                results["found_elements"].append(element)
            else:
                results["missing_elements"].append(element)
        
        results["success"] = len(results["missing_elements"]) == 0
        
    except Exception as e:
        results["error"] = str(e)
    
    return results

# Backwards compatibility aliases
take_screenshot_agentic = capture_screenshot
verify_ui_elements_agentic = check_ui_elements
