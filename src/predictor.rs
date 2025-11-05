use crate::data::DataPoint;
use crate::model::LinearRegression;

pub struct BehaviorPredictor {
    model: LinearRegression,
}

impl BehaviorPredictor {
    pub fn new() -> Self {
        Self {
            model: LinearRegression::new(),
        }
    }

    pub fn train(&mut self, data: &[DataPoint]) {
        println!("Training behavior prediction model...");
        self.model.train(data);
    }

    pub fn predict(&self, data_point: &DataPoint) -> f64 {
        self.model.predict(&data_point.features)
    }

    pub fn batch_predict(&self, data: &[DataPoint]) -> Vec<f64> {
        data.iter()
            .map(|point| self.predict(point))
            .collect()
    }

    pub fn evaluate(&self, test_data: &[DataPoint]) -> f64 {
        self.model.mean_squared_error(test_data)
    }

    pub fn get_coefficients(&self) -> &[f64] {
        self.model.get_coefficients()
    }

    pub fn get_intercept(&self) -> f64 {
        self.model.get_intercept()
    }

    pub fn is_trained(&self) -> bool {
        self.model.is_trained()
    }
}