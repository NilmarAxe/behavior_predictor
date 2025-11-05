use crate::predictor::BehaviorPredictor;
use crate::scenario::Scenario;
use crate::data::DataPoint;

pub struct OptimizationResult {
    pub best_features: Vec<f64>,
    pub predicted_score: f64,
    pub iterations: usize,
    pub confidence: f64,
}

pub struct ScenarioOptimizer<'a> {
    predictor: &'a BehaviorPredictor,
}

impl<'a> ScenarioOptimizer<'a> {
    pub fn new(predictor: &'a BehaviorPredictor) -> Self {
        Self { predictor }
    }

    pub fn optimize(&mut self, scenario: &Scenario, iterations: usize) -> OptimizationResult {
        let mut best_score = f64::NEG_INFINITY;
        let mut best_features = vec![0.0; 4];
        let mut scores = Vec::with_capacity(iterations);

        for i in 0..iterations {
            let features = scenario.config.generate_random_features();
            let data_point = DataPoint::new(features.clone());
            let score = self.predictor.predict(&data_point);

            scores.push(score);

            if score > best_score {
                best_score = score;
                best_features = features;
            }
        }

        // Calculate confidence based on score distribution
        let mean_score = scores.iter().sum::<f64>() / scores.len() as f64;
        let variance = scores.iter()
            .map(|s| (s - mean_score).powi(2))
            .sum::<f64>() / scores.len() as f64;
        let std_dev = variance.sqrt();

        let confidence = if std_dev > 0.0 {
            ((best_score - mean_score) / std_dev).min(3.0) / 3.0
        } else {
            1.0
        };

        OptimizationResult {
            best_features,
            predicted_score: best_score,
            iterations,
            confidence: confidence.max(0.0).min(1.0),
        }
    }

    pub fn grid_search(&self, scenario: &Scenario, grid_points: usize) -> OptimizationResult {
        let config = &scenario.config;
        let age_step = (config.age_range.1 - config.age_range.0) / grid_points as f64;
        let income_step = (config.income_range.1 - config.income_range.0) / grid_points as f64;
        let exp_step = (config.experience_range.1 - config.experience_range.0) / grid_points as f64;
        let act_step = (config.activity_range.1 - config.activity_range.0) / grid_points as f64;

        let mut best_score = f64::NEG_INFINITY;
        let mut best_features = vec![0.0; 4];
        let mut iterations = 0;

        for age_i in 0..grid_points {
            let age = config.age_range.0 + age_i as f64 * age_step;
            for income_i in 0..grid_points {
                let income = config.income_range.0 + income_i as f64 * income_step;
                for exp_i in 0..grid_points {
                    let exp = config.experience_range.0 + exp_i as f64 * exp_step;
                    for act_i in 0..grid_points {
                        let act = config.activity_range.0 + act_i as f64 * act_step;
                        
                        let features = vec![age, income, exp, act];
                        let data_point = DataPoint::new(features.clone());
                        let score = self.predictor.predict(&data_point);
                        
                        iterations += 1;

                        if score > best_score {
                            best_score = score;
                            best_features = features;
                        }
                    }
                }
            }
        }

        OptimizationResult {
            best_features,
            predicted_score: best_score,
            iterations,
            confidence: 0.95, // Grid search provides high confidence
        }
    }
}