class LinearRegressionFromScratch:
    def __init__(self):
        # The computer starts with initial blind guesses
        self.m = 0.0  # Slope (Multiplier / Price per unit size)
        self.c = 0.0  # Intercept (Base cost of land)

    def predict(self, x):
        # Your exact formula: y = mx + c
        return self.m * x + self.c

    def fit(self, x_data, y_real_data, epochs, lr):
        """
        epochs: How many times the computer looks at the whole dataset to learn
        lr: Learning Rate (size of the step down the error valley)
        """
        n = len(x_data)  # Number of data points/houses
        
        for epoch in range(epochs):
            # Reset gradients for this learning step
            m_gradient = 0
            c_gradient = 0
            
            # Loop through every single data point to look at mistakes
            for i in range(n):
                x = x_data[i]
                y_real = y_real_data[i]
                y_predicted = self.predict(x)
                
                # Calculating the direction and scale of the mistakes (Calculus)
                m_gradient += -2 * x * (y_real - y_predicted)
                c_gradient += -2 * (y_real - y_predicted)
            
            # Take the average gradient for the dataset
            m_gradient = m_gradient / n
            c_gradient = c_gradient / n
            
            # Update m and c by subtracting a tiny fraction of the gradient
            self.m = self.m - (lr * m_gradient)
            self.c = self.c - (lr * c_gradient)