use rand::Rng;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DataPoint {
    pub features: Vec<f64>,
    pub target: Option<f64>,
}

impl DataPoint {
    pub fn new(features: Vec<f64>) -> Self {
        Self {
            features,
            target: None,
        }
    }

    pub fn with_target(features: Vec<f64>, target: f64) -> Self {
        Self {
            features,
            target: Some(target),
        }
    }

    pub fn feature_count(&self) -> usize {
        self.features.len()
    }
}

pub struct DataLoader;

impl DataLoader {
    /// Generate synthetic behavioral data
    /// Features: [age, income, years_of_experience, monthly_activity]
    /// Target: engagement_score (0-100)
    pub fn generate_synthetic_data(n: usize) -> Vec<DataPoint> {
        let mut rng = rand::thread_rng();
        let mut dataset = Vec::with_capacity(n);

        for _ in 0..n {
            let age = rng.gen_range(18.0..65.0);
            let income = rng.gen_range(20000.0..150000.0);
            let experience = rng.gen_range(0.0..15.0);
            let activity = rng.gen_range(10.0..300.0);

            // True underlying relationship with noise
            let score = 
                20.0 +
                (age * 0.3) +
                (income / 1000.0 * 0.15) +
                (experience * 2.5) +
                (activity * 0.2) +
                rng.gen_range(-10.0..10.0); // noise

            let score = score.max(0.0).min(100.0);

            dataset.push(DataPoint::with_target(
                vec![age, income, experience, activity],
                score,
            ));
        }

        dataset
    }

    pub fn normalize_features(data: &mut [DataPoint]) {
        if data.is_empty() {
            return;
        }

        let n_features = data[0].feature_count();
        
        for j in 0..n_features {
            let values: Vec<f64> = data.iter().map(|d| d.features[j]).collect();
            let mean = values.iter().sum::<f64>() / values.len() as f64;
            let std = Self::calculate_std(&values, mean);

            if std > 1e-10 {
                for point in data.iter_mut() {
                    point.features[j] = (point.features[j] - mean) / std;
                }
            }
        }
    }

    fn calculate_std(values: &[f64], mean: f64) -> f64 {
        let variance = values.iter()
            .map(|v| (v - mean).powi(2))
            .sum::<f64>() / values.len() as f64;
        variance.sqrt()
    }
}