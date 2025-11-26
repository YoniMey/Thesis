/**
 * Integration Guide: Loading Experiment Results into the Dashboard
 * 
 * 1. Generate the JSON file using the Python script.
 *    - The file should be generated using ExperimentResults.to_json(save=True).
 *    - It will be saved to the path specified in save_dir_path.
 * 
 * 2. Move or Copy the JSON file to this directory (src/data).
 *    - Example filename: experiment_results_gpt_120b.json
 * 
 * 3. Import and Add to `index.js`.
 *    - Open `src/data/index.js`.
 *    - Import the new JSON file at the top.
 *    - Add it to the `experiments` array.
 * 
 * Example `index.js`:
 * 
 * ```javascript
 * import exp1 from './experiment_results_gpt_120b.json';
 * import exp2 from './another_experiment.json';
 * 
 * export const experiments = [exp1, exp2];
 * ```
 * 
 * 4. Verify the Dashboard
 *    - Start the dev server (npm run dev).
 *    - Select the new experiment from the control tower.
 */

export const INTEGRATION_GUIDE = true;

