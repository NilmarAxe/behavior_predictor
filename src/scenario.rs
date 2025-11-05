#[derive(Debug, Clone)]
pub struct ScenarioConfig {
    pub age_range: (f64, f64),
    pub income_range: (f64, f64),
    pub experience_range: (f64, f64),
    pub activity_range: (f64, f64),
}

impl ScenarioConfig {
    pub fn validate_features(&self, features: &[f64]) -> bool {
        if features.len() != 4 {
            return false;
        }

        features[0] >= self.age_range.0 && features[0] <= self.age_range.1 &&
        features[1] >= self.income_range.0 && features[1] <= self.income_range.1 &&
        features[2] >= self.experience_range.0 && features[2] <= self.experience_range.1 &&
        features[3] >= self.activity_range.0 && features[3] <= self.activity_range.1
    }

    pub fn generate_random_features(&self) -> Vec<f64> {
        use rand::Rng;
        let mut rng = rand::thread_rng();

        vec![
            rng.gen_range(self.age_range.0..self.age_range.1),
            rng.gen_range(self.income_range.0..self.income_range.1),
            rng.gen_range(self.experience_range.0..self.experience_range.1),
            rng.gen_range(self.activity_range.0..self.activity_range.1),
        ]
    }
}

pub struct Scenario {
    pub name: String,
    pub config: ScenarioConfig,
}

impl Scenario {
    pub fn new(name: &str, config: ScenarioConfig) -> Self {
        Self {
            name: name.to_string(),
            config,
        }
    }
}