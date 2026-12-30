class GradientDescent:
    def get_minimizer(self, iterations: int, learning_rate: float, init: int) -> float:
        x = init
        
        # Objective function: f(x) = x^2
        def objfunc(x: float):
            return x ** 2

        # Derivative:         f'(x) = 2x
        def devfunc(x: float):
            return 2 * x

        for i in range(iterations):
            # Update rule:    x = x - learning_rate * f'(x)
            x -= learning_rate * devfunc(x)

        # Round final answer to 5 decimal places
        return round(x, 5)
