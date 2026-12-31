use clap::{Parser, ArgAction};
use strum::IntoEnumIterator;

use state_array::array_ops::tracker::ArrayProcessingTracker;
use state_array::state_io::state_mmap::MemoryMappedStateArray;
use state_array::StateFileSpace; 
use lightweight_statemodel::policies::{EstimationPolicy, NonLinearPolicy};
use state_array_codecs::DataFormat;

use app_commands::{
    SharedCommand,
    execute_create, execute_update, execute_analysis
};

fn print_wrapped_entry(label: &str, description: &str, label_width: usize, max_total_width: usize) {
    let indent_width = 4 + label_width + 4; // "    " + label + " -> "
    let text_budget = max_total_width.saturating_sub(indent_width).max(24);
    let mut current_line = String::new();
    let mut is_first_line = true;

    for word in description.split_whitespace() {
        if !current_line.is_empty() && current_line.len() + 1 + word.len() > text_budget {
            if is_first_line {
                println!("    {:<width$} -> {}", label, current_line, width = label_width);
                is_first_line = false;
            } else {
                println!("{:indent$}{}", "", current_line, indent = indent_width);
            }
            current_line.clear();
        }
        if !current_line.is_empty() {
            current_line.push(' ');
        }
        current_line.push_str(word);
    }

    if is_first_line {
        println!("    {:<width$} -> {}", label, current_line, width = label_width);
    } else if !current_line.is_empty() {
        println!("{:indent$}{}", "", current_line, indent = indent_width);
    }
}


#[derive(Parser, Debug)]
#[command(
    name = "surflux-cli", 
    version = "0.1.0", 
    about = "SurFlux-CLI: Geomorphic Dynamics Framework"
)]
struct CliArgs {
    /// Set maximum logical CPU thread allocation count for the Rayon worker pools
    #[arg(long, short = 't')]
    pub threads: Option<usize>,

    /// Increase logging output verbosity (-v for detailed info, -vv for developer/debug metrics)
    #[arg(long, short = 'v', action = ArgAction::Count)]
    pub verbose: u8,

    /// Active operational track to execute over the memory-mapped arrays
    #[command(subcommand)]
    pub command: SharedCommand,
}

fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync + 'static>> {
    let args = CliArgs::parse();
    
    if let Some(t) = args.threads { 
        let _ = app_commands::configure_global_runtime_pool(t);
    }

    let verbose = args.verbose;

    match args.command {
        SharedCommand::Create { output_state_file, args: c_args } => {
            let file_space = StateFileSpace::new(output_state_file);
            if let Err(err) = file_space.validate_state_extension() {
                eprintln!("[ERROR]: {}", err);
                std::process::exit(1);
            }
            let tracker = ArrayProcessingTracker::new(1);
            execute_create(verbose, file_space, c_args, tracker)?;
        },
        
        SharedCommand::Update { input_state_file, output_state_file, args: u_args } => {
            let file_space = StateFileSpace::new(input_state_file);
            if let Err(err) = file_space.validate_state_extension() {
                eprintln!("[ERROR]: {}", err);
                std::process::exit(1);
            }
            
            // Open existing database handle to read static grid dimensions
            let existing_db = MemoryMappedStateArray::open_existing(&file_space.state_path)?;
            
            let policy = EstimationPolicy {
                robust: u_args.robust,
                k0: u_args.robust_k0 as f64,
                adaptive: u_args.adaptive,
                c0: u_args.adaptive_c0 as f64,
                c1: u_args.adaptive_c1.map(|val| val as f64),
                init_p_diag: existing_db.header.init_p_diag as f64,
                wls_anchored: u_args.wls_anchored,
                fim_reset: u_args.fim_reset,
            };
            let non_linear_policy = NonLinearPolicy { 
                max_iterations: u_args.max_iter, 
                epsilon: u_args.epsilon, 
                lm_lambda: u_args.lm_lambda 
            };
            let total_cells = existing_db.header.grid_width * existing_db.header.grid_height;
            drop(existing_db); // Terminate file mapping handles before parallel execution or copy
            
            let tracker = ArrayProcessingTracker::new(total_cells as usize);
            execute_update(
                verbose,
                file_space,
                output_state_file,
                u_args,
                policy,
                non_linear_policy,
                tracker,
            )?;
        },
        
        SharedCommand::Analyze { input_state_file, parameters, frame, prob_weighted } => {
            let file_space = StateFileSpace::new(input_state_file);
            if let Err(err) = file_space.validate_state_extension() {
                eprintln!("[ERROR]: {}", err);
                std::process::exit(1);
            }

            let default_frame = geomorphic_analysis::ReferenceFrame::from(frame);
            let mut seen = std::collections::HashSet::with_capacity(parameters.len());
            let mut requests = Vec::with_capacity(parameters.len());

            for spec in parameters {
                let req = spec.resolve(default_frame, prob_weighted);
                if seen.insert(req) {
                    requests.push(req);
                }
            }

            execute_analysis(verbose, file_space, requests)?;
        },
        
        SharedCommand::Import { output_state_file, input_archive } => {
            let file_space = StateFileSpace::new(output_state_file);
            if let Err(err) = file_space.validate_state_extension() {
                eprintln!("[ERROR]: {}", err);
                std::process::exit(1);
            }
            app_commands::execute_import(verbose, file_space, input_archive)?;
        },
        
        SharedCommand::Export { input_state_file, output_archive } => {
            let file_space = StateFileSpace::new(input_state_file);
            if let Err(err) = file_space.validate_state_extension() {
                eprintln!("[ERROR]: {}", err);
                std::process::exit(1);
            }
            app_commands::execute_export(verbose, file_space, output_archive)?;
        },
        
        SharedCommand::ListFormats => {
            println!("\n=================================================");
            println!("  SurFlux Data Interoperability Formats Registry  ");
            println!("==================================================");
            for format in DataFormat::iter() {
                match format {
                    DataFormat::Parquet => println!("    .parquet -> Columnar Analytical Data Tables (Apache Parquet)"),
                    DataFormat::Zarr    => println!("    .zarr    -> Cloud-Native Multi-Dimensional Spatial Tensors"),
                }
            }
            println!();
        },
        
        SharedCommand::ListLayers => {
            use geomorphic_analysis::{GeomorphicParameter, ParameterCategory};
            use strum::EnumMessage;

            let term_width = std::env::var("COLUMNS")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(96);

            println!("\n==========================================");
            println!("  SurFlux Geomorphic Parameter Registry  ");
            println!("==========================================");
            for category in ParameterCategory::iter() {
                println!("\n  [ {} ]", category);
                for param in GeomorphicParameter::iter().filter(|p| p.category() == category) {
                    let caps = param.capabilities();
                    let mut tags = Vec::with_capacity(4);
                    if caps.supports_frame {
                        tags.push("frame".to_string());
                    }
                    if caps.supports_prob_weighting {
                        tags.push("weighted".to_string());
                    }
                    if caps.min_polynomial_order > 0 {
                        tags.push(format!("poly>={}", caps.min_polynomial_order));
                    }
                    if caps.min_kinematic_order > 0 {
                        tags.push(format!("kin>={}", caps.min_kinematic_order));
                    }
                    if caps.requires_translation {
                        tags.push("advection".to_string());
                    }

                    let desc = if tags.is_empty() {
                        param.get_message().unwrap_or("").to_string()
                    } else {
                        format!("{} [{}]", param.get_message().unwrap_or(""), tags.join(", "))
                    };

                    print_wrapped_entry(
                        &param.to_string(),
                        &desc,
                        38,
                        term_width,
                    );
                }
            }
            println!();
        }
    }

    Ok(())
}
