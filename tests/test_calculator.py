import pytest

from agent.tools import CalculatorError, SafeCalculator


@pytest.fixture
def calculator():
    return SafeCalculator()


def test_calculator_addition(calculator):
    assert calculator.calculate("2 + 3") == 5


def test_calculator_subtraction(calculator):
    assert calculator.calculate("9 - 4") == 5


def test_calculator_multiplication(calculator):
    assert calculator.calculate("6 * 7") == 42


def test_calculator_division(calculator):
    assert calculator.calculate("20 / 4") == 5


def test_calculator_parentheses(calculator):
    assert calculator.calculate("(2 + 3) * 4") == 20


def test_calculator_division_by_zero(calculator):
    with pytest.raises(CalculatorError, match="Division by zero"):
        calculator.calculate("10 / 0")


@pytest.mark.parametrize(
    "expression",
    ["2 ** 8", "__import__('os')", "2 +", "name", "10 // 3"],
)
def test_invalid_calculator_expressions(calculator, expression):
    with pytest.raises(CalculatorError):
        calculator.calculate(expression)
