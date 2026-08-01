generation_template = """
You are an experienced software engineer working on a repository-level code generation task.

Your goal is to generate complete, correct, and production-ready code that satisfies the requirement below.

You may use the following existing repository functions and content as context:

{topn_content}

Instructions:
1. Analyze the task carefully and reason step by step before coding.
2. Use the provided context when relevant.
3. Ensure the generated code is complete, correct, and consistent with common Python best practices.
4. Do not include explanations or comments outside the code.
5. The final output must contain only a single Python code block wrapped with triple backticks.
6. The code must be executable and self-contained unless explicitly stated otherwise in the task.

Output the final Python code in a Python block.

{requirement}

"""

generation_template_simple = """
# You need to implement the function located at the end of the instruction based on relevant repository information.
# Here are some relevant code fragments from the repo:

{topn_content}

# Please implement the following function:

{requirement}

"""

completion_requirement_template = """
Add a function named `{function_name}` to the existing codebase.
The function should be added into `{file_path}`.
Please implement the following function:

{sig}
"""

generation_refine_template = """
You ar an experienced software engineer, you previously generated the following code for this requirement:

### Original Requirement ###
{requirement}
###

### Initially Generated Code ###
{initial_code}
###

Now, based on newly retrieved context, please re-examine and improve this code:

### New Context ###
{new_context}
###

Please perform the following steps:
1. Compare the new context with your initial implementation and identify discrepancies
2. Analyze how the new context affects the validity or completeness of your initial solution
3. Generate revised, production-ready code that properly integrates all available information
4. Include brief comments explaining significant changes from the initial version

Output only the final Python code in a Python block.

"""