requirement_template = """
Add a function named `{function_name}` to the existing codebase.
The function should be added into `{file_path}`.

The head and the docstring of the function is as follows:
{requirement}

"""

task_description_template = """
The targeted function description and structure of repository are as follows:
```
### Targeted Function ###
{problem_statement}

###

### Repo Structure ###
{structure}

###
```
"""

task_description_wo_structure_template = """
The targeted function description and structure of repository are as follows:
```
### Targeted Function ###
{problem_statement}

###

```
"""

file_system_prompt_without_tool = """
You will be presented with a code generation task description with repository structure to access the source code.
Your task is to find the top-5 most related files based on the task description as context to help you complete the targeted code.
"""

file_summary = """
Based on the available information, reconfirm and provide complete name of the top-5 most likely related files for the task description. 
Since your answer will be processed automatically, please give your answer in the format as follows.
The returned files should be separated by new lines ordered by most to least important and wrapped with ```.
```
file1.py
file2.py
file3.py
file4.py
file5.py
```
Replace the 'file1.py' with the actual file path.
For example, 
```
sklearn/linear_model/__init__.py
sklearn/base.py
```
"""

file_summary_top1 = """
Based on the available information, reconfirm and provide complete name of the top-1 most likely culprit files for the bug. 
Since your answer will be processed automatically, please give your answer in the format as follows.
The returned files should be separated by new lines ordered by most to least important and wrapped with ```
```
file1.py
```
"""

file_guidence_prmpt_without_tool = """
Let's locate the related file step by step using reasoning. 
"""

init_state_prompt_template = """
You will be presented with a code generation task description.
Your task is to find the top-5 most likely related locations as context to help you complete the targeted code based on the task description and the information you retrieved.
I will provide several files' structure.
You should select at most 3 functions as the search start point, and then I will provide their dependency.

### File Structure ###
{file_structure}
###

### Task Description ###
{requirement}
###

The returned functions should be separated by new lines ordered by most to least important and wrapped with ```
Since your answer will be processed automatically, please give your answer in the example format as follows.
```
file_fullpath1.py::Class1.Function1
file_fullpath2.py::Function2
```
"""

graph_construction_template = """
I will give you some code of functions.
Your task is to identify the dependency API from the source code and the global import statements.
### Function Code ###
{code}
###

### Global Import Statements ###
{import_statements}
###

The returned functions should be separated by new lines ordered by most to least important and wrapped with ```
Since your answer will be processed automatically, please give your answer in the example format as follows.
```
file_fullpath1.py::Class1.Function1
file_fullpath2.py::Function2
```
"""

location_system_prompt = """
You will be presented with a code generation task description and tools (function calls) to access the source code.
Your task is to find the top-{k} most likely related locations as context to help you complete the targeted code based on the task description and the information you retrieve using given functions.
{functions}
You have {max_try} chances to call function.
"""

location_system_prompt_ablation = """
You will be presented with a bug report to access the source code of the system under test (SUT).
Since the modification is based on the code repository, the modified locations may include files, classes, and functions, and the modifications may be in the form of addition, deletion, or update.
Your task is to locate the top-5 most likely culprit locations based on the bug report.
"""

location_guidence_prmpt = """
Let's locate the related method step by step using reasoning and function calls. 
I have pre-identified top-5 files that may related to the task. There structures are as follows:
{bug_file_list}

I have pre-identified some start point that may related to the task. They are as follows:
```
{start_point}
```

Avoid making multiple identical calls to save overhead.
You must strictly follow the structure I give to call different tools.

For static functions, you can use 'get_code_of_file_function', and for class functions, you can use 'get_code_of_class_function'.
"""

location_guidence_prmpt_ablation = """
Let's locate the faulty file step by step by reasoning. 
I have pre-identified top-5 files that may contain bugs.
There stuctures are as follows:
{bug_file_list}
"""

location_tool_prompt = """
Function calls you can use are as follows:
* get_code_of_class('file_name', 'class_name') -> Get the code of a specified class in the given file and python project. 'file_name' -> The name of the file. 'class_name' -> The name of the class. *
* get_code_of_class_function('file_name', 'class_name', 'func_name') -> Get the code of a specified function in the given class, file, and python project. 'file_name' -> The name of the file. 'class_name' -> The name of the class. 'func_name' -> The name of the function. *
* get_code_of_file_function('file_name', 'func_name') -> Get the code of a specified function in the given file and python project. 'file_name' -> The name of the file. 'func_name' -> The name of the function. *
* exit() -> Exit function calling to give your final answer when you are confident of the answer. *
"""

location_summary = """
Based on the available information, reconfirm and provide complete name of the top-{k} most likely related locations for the targeted code generation task. 
Before make the final decision, please check weather the function name is correct or not, for static functions, don't add class name.
{bug_file_list}

Please provide the complete set of locations as a function name.
The returned files should be separated by new lines ordered by most to least important and wrapped with ```
Since your answer will be processed automatically, please give your answer in the example format as follows.
```
file_fullpath1.py
function: Class1.Function1

file_fullpath2.py
function: Function2

file_fullpath3.py
function: Class3.Function3

file_fullpath4.py
function: Class4.Function4

file_fullpath5.py
function: Function5
```
Replace the 'file_fullpath.py' with the actual file path, the 'Class' with the actual class name and the 'Function' with the actual function name.
For example, 
```
sklearn/linear_model/__init__.py
function: LinearRegression.fit
```
"""

check_func_retval_template = """
You will be presented with a code generation task description and tools (function calls) to access the source code.
Your task is to find the most likely related functions/classes as context to help you complete the targeted code based on the task description.
<task description>
{problem_statement}
</task description>

Here is a result of a function/class code retried by '{function_call}'.
Please check if the code is related to the task and if the code should be added into context.
<code>
{function_retval}
</code>
Return True if the code is related to the task and should be added into context, otherwise return False.
Since your answer will be processed automatically, please give your answer in the format as follows.
The returned content should be wrapped with ```.
```
True
```
or
```
False
```
"""

ablation_dygraph_prompt_template = """
You will be presented with a code generation task description.
Your task is to find the top-5 most likely related locations as context to help you complete the targeted code based on the task description and the information you retrieved.
I will provide several files' structure.

### File Structure ###
{file_structure}
###

### Task Description ###
{requirement}
###

"""

location_summary_ablation = """
Based on the available information, reconfirm and provide complete name of the top-5 most likely related locations for the targeted code generation task. 
Before make the decision, please check weather the function name is correct or not, for static functions, don't add class name.
The returned files should be separated by new lines ordered by most to least important and wrapped with ```
Since your answer will be processed automatically, please give your answer in the example format as follows.
```
file_fullpath1.py
function: Class1.Function1

file_fullpath2.py
function: Function2

file_fullpath3.py
function: Class3.Function3

file_fullpath4.py
function: Class4.Function4

file_fullpath5.py
function: Function5
```
Replace the 'file_fullpath.py' with the actual file path, the 'Class' with the actual class name and the 'Function' with the actual function name.
For example, 
```
sklearn/linear_model/__init__.py
function: LinearRegression.fit
```
"""

call_function_prompt = """
Now call a function in this format 'FunctionName(Argument)' in a single line without any other word or signal (such as ```).
Don't call the same function you've previous called, because this may waste your context length.
Wrap your function call in a python code block like this:
```python
FunctionName(Argument)
```
"""

next_call = """
Now, call the next function in the same format as before.
"""

format_correct_prompt = """
Here is a localization result, but it seems not in the correct format. Please correct it.
The returned files should be separated by new lines ordered by most to least important and wrapped with ```
This is an example of expected output:
```
sklearn/linear_model/__init__.py
sklearn/base.py
```

Please help me corrct the following result.
{res}
"""

file_reflection_prompt = """
Please look through the following code generation task description and Repository structure and provide a list of files that one would need to be seen as context.
I have already find 5 relevent files. Accrording to the import relations, construct the call graph first.
Then, Rank them again and reflect the result.

### Task Description ###
{problem_statement}

###

### Repository Structure ###
{structure}

###

### Files To Be Ranked ###
{pre_files}

###

### Import Relations ###
{import_content}
###


Please only provide the full path and return top 5 files.
The returned files should be separated by new lines ordered by most to least important and wrapped with ```
For example:
```
file1.py
file2.py
file3.py
file4.py
file5.py
```
Note: file1.py indicates the top-1 file, file2.py indicates the top-2 file, and so on. Do not include test files.
"""

file_prompt_new = """
You will be presented with a bug report with repository structure to access the source code of the system under test (SUT).
Your task is to locate the most likely culprit locations based on the bug report and return in the following format.
```
PathName::ClassName.MethodName
PathName::MethodName
```
The returned files should be separated by new lines ordered by most to least important and wrapped with ```.
For example:
```
sympy/geometry/point.py::Point
```
"""
