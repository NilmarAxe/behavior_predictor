mod data;
mod model;
mod optimizer;
mod predictor;
mod scenario;

use data::{DataLoader, DataPoint};
use model::LinearRegression;
use optimizer::ScenarioOptimizer;
use predictor::BehaviorPredictor;
use scenario::{Scenario, ScenarioConfig};

fn main() {
    println!("Initializing Behavior Prediction System\n");

    // Load synthetic dataset
    let dataset = DataLoader::generate_synthetic_data(500);
    println!("Generated {} data points", dataset.len());

    // Split data into training and testing sets
    let split_idx = (dataset.len() as f64 * 0.8) as usize;
    let (train_data, test_data) = dataset.split_at(split_idx);

    // Initialize and train predictor
    let mut predictor = BehaviorPredictor::new();
    predictor.train(train_data);
    
    println!("\nModel Training Complete");
    println!("Coefficients: {:?}", predictor.get_coefficients());
    println!("Intercept: {:.4}", predictor.get_intercept());

    // Evaluate model performance
    let mse = predictor.evaluate(test_data);
    println!("\nTest Set MSE: {:.6}", mse);

    // Run single prediction
    let sample = DataPoint::new(vec![25.0, 50000.0, 3.5, 120.0]);
    let prediction = predictor.predict(&sample);
    println!("\nSample Prediction:");
    println!("Input: {:?}", sample.features);
    println!("Predicted Score: {:.2}", prediction);

    // Scenario optimization
    println!("\n--- Scenario Optimization ---");
    
    let scenarios = vec![
        Scenario::new("High Engagement", ScenarioConfig {
            age_range: (20.0, 35.0),
            income_range: (40000.0, 80000.0),
            experience_range: (2.0, 6.0),
            activity_range: (100.0, 200.0),
        }),
        Scenario::new("Premium Segment", ScenarioConfig {
            age_range: (30.0, 50.0),
            income_range: (80000.0, 150000.0),
            experience_range: (5.0, 10.0),
            activity_range: (150.0, 250.0),
        }),
        Scenario::new("Budget Conscious", ScenarioConfig {
            age_range: (18.0, 30.0),
            income_range: (20000.0, 45000.0),
            experience_range: (0.5, 3.0),
            activity_range: (50.0, 120.0),
        }),
    ];

    let mut optimizer = ScenarioOptimizer::new(&predictor);
    
    for scenario in scenarios {
        let result = optimizer.optimize(&scenario, 1000);
        println!("\nScenario: {}", scenario.name);
        println!("  Best Features: {:?}", result.best_features);
        println!("  Expected Score: {:.2}", result.predicted_score);
        println!("  Optimization Iterations: {}", result.iterations);
        println!("  Confidence: {:.1}%", result.confidence * 100.0);
    }

    // Batch prediction analysis
    println!("\n--- Batch Analysis ---");
    let batch = DataLoader::generate_synthetic_data(50);
    let predictions = predictor.batch_predict(&batch);
    
    let avg_prediction: f64 = predictions.iter().sum::<f64>() / predictions.len() as f64;
    let max_prediction = predictions.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let min_prediction = predictions.iter().cloned().fold(f64::INFINITY, f64::min);
    
    println!("Batch Size: {}", predictions.len());
    println!("Average Score: {:.2}", avg_prediction);
    println!("Max Score: {:.2}", max_prediction);
    println!("Min Score: {:.2}", min_prediction);
}