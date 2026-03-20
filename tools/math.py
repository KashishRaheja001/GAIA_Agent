from langchain_core.tools import tool
import math

@tool 
def add_numbers(num1: float, num2: float) -> float:
    """Add two numbers."""
    return num1 + num2

@tool
def subtract_numbers(num1: float, num2: float) -> float:
    """Subtract the second number from the first."""
    return num1 - num2

@tool
def multiply_numbers(num1: float, num2: float) -> float:
    """Multiply two numbers."""
    return num1 * num2  

@tool
def divide_numbers(num1: float, num2: float) -> float:      
    """Divide the first number by the second. Raises an error if the second number is zero."""
    if num2 == 0:
        raise ValueError("Cannot divide by zero.")
    return num1 / num2  

@tool
def power_numbers(base: float, exponent: float) -> float:
    """Raise the base to the power of the exponent."""
    return math.pow(base, exponent) 

@tool
def sqrt_number(num: float) -> float:
    """Return the square root of a number. Raises an error if the number is negative."""
    if num < 0:
        raise ValueError("Cannot take the square root of a negative number.")
    return math.sqrt(num)

@tool
def log_number(num: float, base: float = math.e) -> float:  
    """Return the logarithm of a number to the specified base. Raises an error if the number is non-positive or if the base is invalid."""
    if num <= 0:
        raise ValueError("Cannot take the logarithm of a non-positive number.")
    if base <= 1:
        raise ValueError("Base must be greater than 1.")
    return math.log(num, base)

@tool
def factorial_number(num: int) -> int:
    """Return the factorial of a non-negative integer. Raises an error if the number is negative."""
    if num < 0:
        raise ValueError("Cannot take the factorial of a negative number.")
    return math.factorial(num)

@tool
def gcd_numbers(num1: int, num2: int) -> int:
    """Return the greatest common divisor of two integers."""
    return math.gcd(num1, num2)

