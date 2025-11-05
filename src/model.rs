use nalgebra::{DMatrix, DVector};
use crate::data::DataPoint;

pub struct LinearRegression {
    coefficients: Vec<f64>,
    intercept: f64,
    trained: bool,
}

impl LinearRegression {
    pub fn new() -> Self {
        Self {
            coefficients: Vec::new(),
            intercept: 0.0,
            trained: false,
        }
    }

    pub fn train(&mut self, data: &[DataPoint]) {
        if data.is_empty() {
            panic!("Cannot train on empty dataset");
        }

        let n = data.len();
        let m = data[0].feature_count();

        // Construct design matrix X and target vector y
        let mut x_data = Vec::with_capacity(n * m);
        let mut y_data = Vec::with_capacity(n);

        for point in data {
            x_data.extend_from_slice(&point.features);
            y_data.push(point.target.expect("Training data must have targets"));
        }

        let x = DMatrix::from_row_slice(n, m, &x_data);
        let y = DVector::from_vec(y_data);

        // Compute mean of features and target
        let x_mean = x.column_mean();
        let y_mean = y.mean();

        // Center the data
        let x_centered = &x - DMatrix::from_rows(&vec![x_mean.transpose(); n]);
        let y_centered = &y - DVector::from_element(n, y_mean);

        // Compute coefficients using normal equation: β = (X^T X)^-1 X^T y
        let xt = x_centered.transpose();
        let xtx = &xt * &x_centered;
        let xty = &xt * &y_centered;

        match xtx.try_inverse() {
            Some(xtx_inv) => {
                let beta = xtx_inv * xty;
                self.coefficients = beta.as_slice().to_vec();
                
                // Compute intercept
                let x_mean_vec: Vec<f64> = x_mean.iter().cloned().collect();
                let predicted_mean: f64 = self.coefficients.iter()
                    .zip(x_mean_vec.iter())
                    .map(|(c, x)| c * x)
                    .sum();
                self.intercept = y_mean - predicted_mean;
                
                self.trained = true;
            }
            None => panic!("Matrix is singular, cannot compute inverse"),
        }
    }

    pub fn predict(&self, features: &[f64]) -> f64 {
        if !self.trained {
            panic!("Model must be trained before prediction");
        }

        let prediction: f64 = self.coefficients.iter()
            .zip(features.iter())
            .map(|(c, x)| c * x)
            .sum();

        prediction + self.intercept
    }

    pub fn get_coefficients(&self) -> &[f64] {
        &self.coefficients
    }

    pub fn get_intercept(&self) -> f64 {
        self.intercept
    }

    pub fn is_trained(&self) -> bool {
        self.trained
    }

    pub fn mean_squared_error(&self, data: &[DataPoint]) -> f64 {
        let mut total_error = 0.0;
        
        for point in data {
            let predicted = self.predict(&point.features);
            let actual = point.target.expect("Data must have target for evaluation");
            let error = predicted - actual;
            total_error += error * error;
        }

        total_error / data.len() as f64
    }
}