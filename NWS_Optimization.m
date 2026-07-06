% New World Screwworm vanguard model built by Trevor Reckell
% This is a optimization for C. hominivorax ODE Model

function NWS_Optimization()

    %data
    % Florida Key Deer data 
    % USFWS Phase I Report 
    data1.time_days = [0, 14, 31, 45, 62, 76, 92, 106, 123, 137, 153, 167]; 
    data1.cum_deaths = [3, 4, 10, 11, 14, 31, 88, 127, 131, 132, 133, 133]; 

    %WAHIS Central American Incursion Data
    % can get from csv also hardcoded, get from csv structure so can use
    % other data sets in future
    disp('loading WAHIS CSV data');
    try
        wahis_opts = detectImportOptions('Quantitative data 2026-06-15.csv');
        wahis_opts.VariableNamingRule = 'preserve';
        wahis_df = readtable('Quantitative data 2026-06-15.csv', wahis_opts);
        
        % Filter for invasion front countries
        % Exclude Panama here to remove the endemic/barrier background 
        % cases, ensuring we are exclusively modeling the pure northward invasion.
        invasion_countries = ["Costa Rica", "Nicaragua", "Honduras", "El Salvador", ...
                              "Guatemala", "Belize", "Mexico", "United States of America"];
        
        target_idx = ismember(string(wahis_df.Country), invasion_countries);
        wahis_df = wahis_df(target_idx, :);
        
        %clean Cases column (replace '-' with '0', convert to double)
        cases_str = string(wahis_df.Cases);
        cases_str(cases_str == "-") = "0";
        cases_num = double(cases_str);
        wahis_df.CasesNum = cases_num;
        
        % Aggregate cases by Semester and Year, semesters: 'Jan-Jun' -> roughly day 182, 'Jul-Dec' -> roughly day 365
        % 2023 = base year (t=0)
        semesters = unique(wahis_df(:, {'Year', 'Semester'}));
        semesters = sortrows(semesters, {'Year', 'Semester'});
        
        data2.time_days = zeros(1, height(semesters));
        data2.cum_cases = zeros(1, height(semesters));
        current_cum = 0;
        
        for i = 1:height(semesters)
            yr = semesters.Year(i);
            sem = string(semesters.Semester{i});
            
            %calculate elapsed days since Jan 1, 2023
            days_elapsed = (yr - 2023) * 365;
            if contains(sem, 'Jan-Jun')
                days_elapsed = days_elapsed + 182; %end of June
            else
                days_elapsed = days_elapsed + 365; % end of Dec
            end
            data2.time_days(i) = days_elapsed;
            
            % sum cases for period
            idx = (wahis_df.Year == yr) & (string(wahis_df.Semester) == sem);
            period_cases = sum(wahis_df.CasesNum(idx), 'omitnan');
            current_cum = current_cum + period_cases;
            data2.cum_cases(i) = current_cum;
        end
    catch ME
        warning('Failed to parse CSV. Falling back to pre-calculated WAHIS array.');
        %allback array based on the 128,652 total cases analyzed previously
        data2.time_days = [182, 365, 547, 730, 912, 1095, 1277]; 
        data2.cum_cases = [0,   57,  2943, 24104, 50822, 69614, 69817];
    end

% particle swarm (optimization algo) settings
    pool = gcp; % will create a pool if none exists
    numWorkers = pool.NumWorkers;
    disp(numWorkers);
   format long
    pso_opts = optimoptions('particleswarm', ...
        'UseParallel', true, ... 
        'SwarmSize', numWorkers*220, ...
        'MaxIterations', 600, ...          %5000 normal
        'MaxStallIterations', 50, ... 
        'InertiaRange', [0.7, 1.2], ...
        'SelfAdjustmentWeight', 2.5, ...
        'SocialAdjustmentWeight', 0.8, ...
        'HybridFcn', @fmincon, ...    % Automatically runs fmincon at the end!
        'FunctionTolerance', 1e-12, ... 
        'Display', 'iter');
    % pso_opts = optimoptions('particleswarm', ...
    %     'UseParallel', true, ... 
    %     'SwarmSize', numWorkers*100, ...
    %     'MaxIterations', 5000, ...          %5000 normal
    %     'MaxStallIterations', 500, ... 
    %     'InertiaRange', [0.7, 1.5], ...
    %     'SelfAdjustmentWeight', 2.5, ...
    %     'SocialAdjustmentWeight', 0.8, ...
    %     'HybridFcn', @fmincon, ...    % Automatically runs fmincon at the end!
    %     'FunctionTolerance', 1e-12, ... 
    %     'Display', 'iter');

    %fixed Biological Parameters (From Literature)
    fixed.c = 3.0;            
    fixed.epsilon = 1e-6; 
    fixed.mu_W = 0.001;       
    fixed.mu_D = 0.0005;      
    fixed.rho_W = 0.02;       
    fixed.rho_D = 0.05;       
    fixed.omega_W = 0.05;     
    fixed.omega_D = 0.1;
    fixed.eta = 1;
    
    % adjusted daily rates
    fixed.phi = 20;           %daily eggs per fly (accounting for 3-4 day cycle & 50% female)
    fixed.mu_E = 0.8;         
    fixed.delta_E = 0.1;      
    fixed.mu_L = 0.2;         
    fixed.delta_L = 0.05;
    fixed.mu_P = 0.05;        
    fixed.delta_P = 0.02;
    fixed.delta_A = 0.15;     %Adult mortality (approx 6-7 day lifespan)

    % Wildlife baseline (Key Deer Data)
    disp('Starting key deer data fit');
    %kdd bounds
    %params being fit: [beta_W, alpha_W, kappa, A0_KeyDeer]
    lb_p1 = [1e-6, 1e-4,  1e-8,  1e-7];    
    ub_p1 = [1.0,  1.0,   0.5,   1];
    
    obj_fun_p1 = @(params) Log_SSE_Phase1(params, data1, fixed);
    
    % optimizer run for 4 (commented out once fit)
    %[opt_params_final1, pso_fval1] = particleswarm(obj_fun_p1, 4, lb_p1, ub_p1, pso_opts);
    
    % Extract locked Kdd Parameters previously fit
    pso_fval1=0.4781;
    opt_params_final1(1)=0.0006224412695922;
    opt_params_final1(2)=0.6135080635785742;
    opt_params_final1(3)=1.6896141354795303e-05;
    opt_params_final1(4)=0.0000594714650816;
    
    fixed.beta_W = opt_params_final1(1);
    fixed.alpha_W = opt_params_final1(2);
    fixed.kappa = opt_params_final1(3);
    
    disp('Kdd Locked Parameters:');
    fprintf('Beta_W (Island Trans.): %.16f\n', fixed.beta_W);
    fprintf('Alpha_W (Mortality): %.16f\n', fixed.alpha_W);
    fprintf('Kappa (Crowding): %.16e\n', fixed.kappa);
    fprintf('Initial Fly (A0): %.16f\n\n', opt_params_final1(4));

    % WAHIS data fitting
    disp('Starting WAHIS data fitting');
    %bounds
    %params being  fit: [beta_D, tau_D, p_W (Jungle Fraction), A0 (Initial Flies)]
    % lb_p2 = [1e-6, 1e-5, 0.001,   1];   
    % ub_p2 = [1.0,  1.0,  0.9999, 1000000]; 
    % lb_p2 = [1e-9,  0.00001, 0.01, 1e-12];   
    % ub_p2 = [1e-2,  0.33, 0.99, 1e-3];
    lb_p2 = [1e-9,  1e-9, 0.01, 1e-12];   
    ub_p2 = [1e-2,  0.3, 0.99, 1e-3];
    
    obj_fun_p2 = @(params) Log_SSE_Phase2(params, data2, fixed);
    
     % optimizer run for 4 (commented out once fit)
    %[opt_params_final2, pso_fval2] = particleswarm(obj_fun_p2, 4, lb_p2, ub_p2, pso_opts);
    
    % Extract locked WAHIS Parameters previously fit
    opt_params_final2(1)=0.0000058291680952;
    opt_params_final2(2)=0.0000000010120000;
    opt_params_final2(3)=0.3225918603980135;
    opt_params_final2(4)=0.0000008818732310;
    pso_fval2=0.052134;
   

    fixed.beta_D = opt_params_final2(1);
    fixed.tau_D = opt_params_final2(2);
    fixed.p_W = opt_params_final2(3);
    final_A0 = opt_params_final2(4);
    
    disp('WAHIS data Locked Parameters:');
    fprintf('Beta_D (Cont. Trans.): %.16f\n', fixed.beta_D);
    fprintf('Tau_D (Intervention): %.16f\n', fixed.tau_D);
    fprintf('p_W (Jungle): %.16f\n', fixed.p_W);
    fprintf('Initial Fly (A0): %.16f\n\n', final_A0);
    
    %Fitting plots
    %run sims again for plot
    [t_sim1, y_sim1] = Run_NWS_Model([0, max(data1.time_days)], [fixed.beta_W, fixed.alpha_W, fixed.kappa, opt_params_final1(4)], fixed, 1);
    [t_sim2, y_sim2] = Run_NWS_Model([0, max(data2.time_days)], [fixed.beta_D, fixed.tau_D, fixed.p_W, final_A0], fixed, 2);
    
    %kdd
    figure('Position', [100, 100, 800, 600]);
    plot(data1.time_days, data1.cum_deaths, 'ko', 'MarkerFaceColor', [0.8500, 0.3250, 0.0980], 'MarkerSize', 7); 
    hold on;
    plot(t_sim1, y_sim1(:, 13), '-', 'Color', [0, 0.4470, 0.7410, 0.7],'LineWidth', 4); % y(13) is Cum_Dead_W
    title('Key Deer Baseline (fitting wildlife parameters)','Fontsize',24);
    xlabel('Days Elapsed (since July 1st, 2016)','Fontsize',20); ylabel('Cumulative Mortality (\alpha_W I_W)','Fontsize',20);
    legend('Observed (USFWS)', 'Model Fit', 'Location', 'NorthWest');
    grid on;
    hold off

    %WAHIS
    figure('Position', [100, 100, 800, 600]);
    plot(data2.time_days, data2.cum_cases, 'o', 'MarkerFaceColor', [0.8500, 0.3250, 0.0980], 'MarkerSize', 7); 
    hold on;
    plot(t_sim2, y_sim2(:, 14), '-', 'Color', [0, 0.4470, 0.7410, 0.7],'LineWidth', 4); % y(14) is Cum_Inc_D
    title('Phase 2 Fit: Central American Outbreak','Fontsize',24);
    xlabel('Days Elapsed (since Jan. 1st 2023)','Fontsize',20); ylabel('Cumulative Cattle Cases','Fontsize',20);
    legend('Observed (WAHIS)', 'Model Fit', 'Location', 'Best');
    grid on;
   % %  % Generate a smooth timeline to show the true shape of the pchip interpolation
   % %  t_ms_plot = [0, 365, 430,    600,    1000,    2000];
   % %  M_ms_plot = [0,   0, 5e3,    5e4,    8.85e7, 8.85e7];
   % %  MS_interp_plot = griddedInterpolant(t_ms_plot, M_ms_plot, 'pchip', 'nearest');
   % % t_spline = linspace(0, 1350, 500); 
   % %  M_spline = MS_interp_plot(t_spline);
   % %  % Scale the SIT data so the 10,000,000 peak perfectly aligns with the 69,817 case peak
   % %  scale_factor = 8.85e7 / 69817;
   % %  M_spline_scaled = M_spline / scale_factor;
   % %  %plot(t_spline, M_spline_scaled, 'm--', 'LineWidth', 2, 'DisplayName', 'SIT Deployed (Scaled)');


% stats for to evaluate models
    
    % kdd fit
    sim_p1_interp = interp1(t_sim1, y_sim1(:, 13), data1.time_days, 'linear', 'extrap');
    sse_p1 = sum((data1.cum_deaths - sim_p1_interp).^2);
    SST_p1 = sum((data1.cum_deaths - mean(data1.cum_deaths)).^2);
    R2_p1 = 1 - (sse_p1 / SST_p1);
    
    n_p1 = length(data1.cum_deaths);
    k_p1 = 4; % 4 fitted parameters: beta_W, alpha_W, kappa, A0
    
    % IC
    AIC_p1 = n_p1 * log(sse_p1 / n_p1) + 2 * k_p1;
    AICc_p1 = AIC_p1 + (2 * k_p1 * (k_p1 + 1)) / (n_p1 - k_p1 - 1);
    BIC_p1 = n_p1 * log(sse_p1 / n_p1) + k_p1 * log(n_p1);

    disp('Kdd baseline');
    fprintf('LT-OLS:      %.6f\n', pso_fval1);
    fprintf('Final SSE:      %.4f\n', sse_p1);
    fprintf('R-Squared:      %.4f\n', R2_p1);
    fprintf('AIC Score:      %.4f\n', AIC_p1);
    fprintf('AICc Score:     %.2f\n', AICc_p1);
    fprintf('BIC Score:      %.2f\n', BIC_p1);
    disp('Fitted Parameters:');
    fprintf('  Beta_W:       %.16f\n', fixed.beta_W);
    fprintf('  Alpha_W:      %.16f\n', fixed.alpha_W);
    fprintf('  Kappa:        %.16e\n', fixed.kappa);
    fprintf('  Initial Fly:  %.16f\n\n', opt_params_final1(4));

    %WAHIS data fit
    sim_p2_interp = interp1(t_sim2, y_sim2(:, 14), data2.time_days, 'linear', 'extrap');
    sse_p2 = sum((data2.cum_cases - sim_p2_interp).^2);
    SST_p2 = sum((data2.cum_cases - mean(data2.cum_cases)).^2);
    R2_p2 = 1 - (sse_p2 / SST_p2);
    n_p2 = length(data2.cum_cases);
    k_p2 = 4; % 4 fitted parameters: beta_D, tau_D, p_W, A0
    
    % IC
    AIC_p2 = n_p2 * log(sse_p2 / n_p2) + 2 * k_p2;
    AICc_p2 = AIC_p2 + (2 * k_p2 * (k_p2 + 1)) / (n_p2 - k_p2 - 1);
    BIC_p2 = n_p2 * log(sse_p2 / n_p2) + k_p2 * log(n_p2);

    disp('WAHIS data fit');
    fprintf('LT-OLS: %.6f\n', pso_fval2);
    fprintf('Final SSE:    %.2f\n', sse_p2);
    fprintf('R-Squared:    %.4f\n', R2_p2);
    fprintf('AIC Score:    %.2f\n', AIC_p2);
    fprintf('AICc Score:   %.2f\n', AICc_p2);
    fprintf('BIC Score:    %.2f\n', BIC_p2);
    disp('Fitted Parameters:');
    fprintf('  Beta_D:       %.16f\n', fixed.beta_D);
    fprintf('  Tau_D:        %.16f\n', fixed.tau_D);
    fprintf('  p_W (Jungle): %.16f\n', fixed.p_W);
    fprintf('  Initial Fly:  %.16f\n', final_A0);


%observation prediction interval using negative binomial
    disp('calculating Negative Binomial PIs');

    % extract platonic ideal ode trajectory, then interpolate optimized cumulative curve to a strict daily grid 
    t_daily = 0:1:max(data2.time_days);
    cum_expected = interp1(t_sim2, y_sim2(:, 14), t_daily, 'linear', 'extrap');

    %calculate daily expected incidence ussing diff to get daily new cases, with floor of 0 so no neg cases 
    inc_expected = [0, diff(cum_expected)];
    inc_expected(inc_expected < 0) = 0;

    % define the overdispersion param r
    % smaller r means more observational noise ( like reporting clumps/delays).
    r_disp = 0.25; %0.16-1; 

    % run stochaschastic noise Monte Carlo
    num_samples = 2000;
    noisy_cum_ensemble = zeros(num_samples, length(t_daily));

    for i = 1:num_samples
        % nbinrnd uses probability parameter p, Mean = r * (1-p)/p  =>  p = r / (r + Mean)
        p_prob = r_disp ./ (r_disp + inc_expected);
        p_prob(inc_expected == 0) = 1; 
        noisy_inc = nbinrnd(r_disp, p_prob); % draw noisy daily incidence from the Negative Binomial distribution

        noisy_cum_ensemble(i, :) = cumsum(noisy_inc); %re-integrate to build the noisy cumulative trajectory
    end

    %calculate prediction percentiles
    PI_lower_95 = prctile(noisy_cum_ensemble, 2.5, 1);
    PI_upper_95 = prctile(noisy_cum_ensemble, 97.5, 1);
    PI_lower_99 = prctile(noisy_cum_ensemble, 0.5, 1);
    PI_upper_99 = prctile(noisy_cum_ensemble, 99.5, 1);

    % plot
    figure('Position', [100, 100, 800, 600]);
    hold on; grid on;

    %99 PI Band (Light Grey)
    fill([t_daily, fliplr(t_daily)], [PI_lower_99, fliplr(PI_upper_99)], ...
        [0.9 0.9 0.9], 'EdgeColor', 'none', 'DisplayName', '99% Prediction Interval');
        
    %95 PI Band (Darker Grey)
    fill([t_daily, fliplr(t_daily)], [PI_lower_95, fliplr(PI_upper_95)], ...
        [0.75 0.75 0.75], 'EdgeColor', 'none', 'DisplayName', '95% Prediction Interval');
    
    %primary optimized fit- blue line
    plot(t_daily, cum_expected, '-', 'Color', [0, 0.4470, 0.7410, 0.7], 'LineWidth', 4, 'DisplayName', 'Model Fit');
    
    %WAHIS Data Points
    plot(data2.time_days, data2.cum_cases, 'o', 'MarkerFaceColor', [0.8500, 0.3250, 0.0980], 'MarkerSize', 8, 'DisplayName', 'Observed (WAHIS)');
    
    title('Central American Outbreak with Observational Noise','Fontsize',24);
    xlabel('Days Elapsed (since January 1st, 2023)','Fontsize',20);
    ylabel('Cumulative Domestic Animal Cases','Fontsize',20);
    legend('Location', 'NorthWest');


    % R_c allee threshold analysis 
    % define specific mortality rates used in the model
    alpha_D = 0.05; % Hardcoded myiasis mortality for cattle in the WAHIS fit
    
    % calc the Intrinsic Basic Reproduction Number (R0)
    term1 = (fixed.phi * fixed.mu_E * fixed.mu_L * fixed.mu_P) / ...
            (2 * fixed.delta_A * (fixed.mu_E + fixed.delta_E) * (fixed.mu_P + fixed.delta_P));
            
    term2_D = (1 - fixed.p_W) / (fixed.mu_L + fixed.delta_L + fixed.tau_D + fixed.mu_D + alpha_D);
    term2_W = fixed.p_W / (fixed.mu_L + fixed.delta_L + fixed.mu_W + fixed.alpha_W);
    
    R0 = term1 * (term2_D + term2_W);
    fprintf('Intrinsic Basic Reproduction Number (R0): %.4f\n', R0);

    % extract the max wild adult fly population (A) from WAHIS fit
    A_peak = max(y_sim2(:, 12));
    fprintf('Peak Wild Adult Fly Biomass (A_peak): %.0f flies\n', A_peak);

    % find the exact theoretical threshold where Rc drops below 1
    % Equation: MS > A * (R0 - 1)
    MS_threshold = A_peak * (R0 - 1);
    fprintf('CRITICAL THRESHOLD: %d standing sterile flies needed to suppress peak.\n\n', round(MS_threshold));

    % generate the Rc Curve as a function of MS (Dynamically scaled x-axis)
    MS_vector = linspace(0, MS_threshold * 1.2, 1000); % Sweep 20% past the threshold
    Rc_vector = R0 .* (A_peak ./ (A_peak + MS_vector));

    %plot the Rc Curve
    figure('Position', [150, 150, 800, 500]);
    plot(MS_vector, Rc_vector, '-','Color', [0, 0.5470, 0.8410] ,'LineWidth', 4, 'DisplayName', 'R_c(M_S) at Epidemic Peak'); hold on;
    yline(1, 'k--', 'LineWidth', 2, 'DisplayName', 'R_c = 1 (Eradication Threshold)');
    
    %threshold points
    plot(MS_threshold, 1, 'ro', 'MarkerSize', 10, 'MarkerFaceColor', 'r', 'DisplayName', 'Intervention Tipping Point');
    
    % Lock axis limits before filling for clean shading
    xlim([0, max(MS_vector)]);
    ylim([0, ceil(R0) + 1]); 
    
    %shade safe eradication zone (Rc < 1)
    fill([MS_threshold, max(MS_vector), max(MS_vector), MS_threshold], ...
         [0, 0, 1, 1], 'g', 'FaceAlpha', 0.1, 'EdgeColor', 'none', 'DisplayName', 'Suppression Regime (R_c < 1)');
    
    title('Suppression Dynamics','Fontsize',24);
    subtitle('Control Reproduction Number (R_c) at Epidemic Peak','Fontsize',20)
    xlabel('Sterile Male Population (M_S)','Fontsize',20);
    ylabel('Control Reproduction Number (R_c)','Fontsize',20);
    grid on;
    legend('Location', 'NorthEast');


    % Temporal sensitivity plot 
    disp('cost of hesitation');
    
    t_sim_end = 1500; %extend simulation to capture the final plateaus
    
    % baseline no shift
    fixed.t_shift = 0;
    [t_base, y_base] = Run_NWS_Model([0, t_sim_end], [fixed.beta_D, fixed.tau_D, fixed.p_W, final_A0], fixed, 2);
    cases_base = max(y_base(:, 14));
    
    % proactive (Shift = -50 Days)
    fixed.t_shift = -50;
    [t_pro, y_pro] = Run_NWS_Model([0, t_sim_end], [fixed.beta_D, fixed.tau_D, fixed.p_W, final_A0], fixed, 2);
    cases_pro = max(y_pro(:, 14));
    
    % delayed (Shift = +50 Days)
    fixed.t_shift = 50;
    [t_del, y_del] = Run_NWS_Model([0, t_sim_end], [fixed.beta_D, fixed.tau_D, fixed.p_W, final_A0], fixed, 2);
    cases_del = max(y_del(:, 14));
    
    %clean shift variable so it doesn't break future runs
    fixed.t_shift = 0; 
    
    %calc the epidemiological impact metrics
    pct_increase = ((cases_del - cases_base) / cases_base) * 100;
    pct_decrease = ((cases_base - cases_pro) / cases_base) * 100;
    
    fprintf('Baseline Peak Cases: %.0f\n', cases_base);
    fprintf('Proactive (-100d) Peak Cases: %.0f (-%.1f%%)\n', cases_pro, pct_decrease);
    fprintf('Delayed (+100d) Peak Cases: %.0f (+%.1f%%)\n\n', cases_del, pct_increase);
    
    figure('Position', [200, 200, 800, 500]);
    plot(t_base, y_base(:, 14), 'b-', 'LineWidth', 4, 'DisplayName', 'Baseline Deployment (Peak Day 1000)'); hold on;
    plot(t_pro, y_pro(:, 14), 'g--', 'LineWidth', 3.5, 'DisplayName', 'Proactive Deployment (-50 Days)');
    plot(t_del, y_del(:, 14), 'r-.', 'LineWidth', 3.5, 'DisplayName', 'Delayed Deployment (+50 Days)');
    
    % WAHIS data
    plot(data2.time_days, data2.cum_cases, 'ko', 'MarkerFaceColor', 'k', 'MarkerSize', 6, 'DisplayName', 'Observed WAHIS Data');

    title('The Cost of SIT Logistical Delay','fontsize',24);
    subtitle('Temporal Sensitivity Analysis ','fontsize',14);
    xlabel('Days Elapsed (since Jan 2023)','fontsize',20);
    ylabel('Cumulative Cattle Cases','fontsize',20);
    grid on;
    legend('Location', 'NorthWest');
    xlim([0, 1500]);


    % Post-Optimization: WILDLIFE KNOCKOUT 

    % We will run the simulation across the exact same historical timeline
    t_span_ko = [0, max(data2.time_days)];
    
    % 1. Baseline Bipartite Model (Wildlife Included)
    % (We already have this from t_sim2 and y_sim2, but we will isolate the final cases)
    baseline_final_cases = max(y_sim2(:, 14));
    
    % 2. Counterfactual Model (Cattle ONLY)
    % We mathematically decouple the wildlife reservoir by setting the spatial 
    % allocation to the jungle (p_W) to strictly 0. All flies must bite cattle.
    fixed_ko = fixed;
    fixed_ko.p_W = 0; 
    
    [t_ko, y_ko] = Run_NWS_Model(t_span_ko, [fixed.beta_D, fixed.tau_D, fixed_ko.p_W, final_A0], fixed_ko, 2);
    ko_final_cases = max(y_ko(:, 14));
    
    % Calculate the massive difference
    pct_missed = ((baseline_final_cases - ko_final_cases) / baseline_final_cases) * 100;
    
    fprintf('Full Bipartite Model (Real Outbreak): %.0f cases\n', baseline_final_cases);
    fprintf('Cattle-Only Counterfactual (p_W = 0): %.0f cases\n', ko_final_cases);
    fprintf('A single-population model underestimates the outbreak by %.1f%%\n\n', pct_missed);

    % Output the exact text for Section 3.3 of the manuscript
    fprintf('MANUSCRIPT TEXT FOR SECTION 3.3:\n');
    fprintf('"When the unmanaged wildlife reservoir was mathematically decoupled from the system (setting p_W = 0), the identical baseline veterinary intervention rate (\\tau_D) was sufficient to severely blunt the outbreak trajectory, resulting in only %.0f total cumulative cases. By ignoring the continuous seeding effect of the wildlife refugium, a standard single-population agricultural model would have underestimated the true Central American invasion by %.1f%%."\n', ...
        ko_final_cases, pct_missed);

    % Plotting Figure 3
    figure('Position', [250, 250, 800, 500]);
    plot(t_sim2, y_sim2(:, 14), 'b-', 'LineWidth', 3, 'DisplayName', 'Bipartite Model (Livestock + Wildlife)'); hold on;
    plot(t_ko, y_ko(:, 14), 'r--', 'LineWidth', 3, 'DisplayName', 'Counterfactual Model (Livestock Only)');
    
    % Anchor the plot with the actual WAHIS data
    plot(data2.time_days, data2.cum_cases, 'ko', 'MarkerFaceColor', 'k', 'MarkerSize', 8, 'DisplayName', 'Observed WAHIS Data');
    
    % Formatting
    title('Bipartite Necessity: Isolating the Wildlife Reservoir Source-Sink Dynamics');
    xlabel('Days Elapsed (since Jan 2023)');
    ylabel('Cumulative Cattle Cases');
    grid on;
    legend('Location', 'NorthWest');


    
    %define exact parameters from optimizations
    alpha_D = 0.05;    % hardcoded cattle mortality
    alpha_W = fixed.alpha_W; % fitted Key Deer mortality 
    
    %biological constant multiplier from the NGM derivation
    C = (fixed.phi * fixed.mu_E * fixed.mu_L * fixed.mu_P) / ...
        (2 * fixed.delta_A * (fixed.mu_E + fixed.delta_E) * (fixed.mu_P + fixed.delta_P));
        
    % create the sens sweep for the wildlife fraction (p_W)
    p_W_sweep = linspace(0, 1, 500);
    R0_sweep = zeros(1, length(p_W_sweep));
    
    % calc R0 across the entire spectrum
    for i = 1:length(p_W_sweep)
        current_pW = p_W_sweep(i);
        current_pD = 1 - current_pW;
        
        term_D = current_pD / (fixed.mu_L + fixed.delta_L + fixed.tau_D + fixed.mu_D + alpha_D);
        term_W = current_pW / (fixed.mu_L + fixed.delta_L + fixed.mu_W + alpha_W);
        
        R0_sweep(i) = C * (term_D + term_W);
    end
    
    %calc specific anchor points
    R0_cattle_only = R0_sweep(1);   % p_W = 0
    R0_wildlife_only = R0_sweep(end); % p_W = 1
    alpha_controlW=fixed.alpha_W;
    % calc the actual fitted R0
    actual_pD = 1 - fixed.p_W;
    term_D_actual = actual_pD / (fixed.mu_L + fixed.delta_L + fixed.tau_D + fixed.mu_D + alpha_D);
    term_W_actual = fixed.p_W / (fixed.mu_L + fixed.delta_L + fixed.mu_W + alpha_controlW);
    R0_actual = C * (term_D_actual + term_W_actual);
    
    fprintf('R0 if 100%% of flies target Cattle (p_W = 0): %.2f\n', R0_cattle_only);
    fprintf('R0 if 100%% of flies target Wildlife (p_W = 1): %.2f\n', R0_wildlife_only);
    fprintf('Actual Fitted R0 (p_W = %.2f): %.2f\n\n', fixed.p_W, R0_actual);

    figure('Position', [300, 300, 800, 500]);
    plot(p_W_sweep, R0_sweep, 'b-', 'LineWidth', 4, 'DisplayName', 'R_0 Dependency'); hold on;
    
    % mark the domestic-only counterfactual
    plot(0, R0_cattle_only, 'r^', 'MarkerSize', 10, 'MarkerFaceColor', 'r', 'DisplayName', 'Model With Only Domestic Populationattle');
    
    %mark true points 
    plot(fixed.p_W, R0_actual, 'go', 'MarkerSize', 10, 'MarkerFaceColor', 'g', 'DisplayName', 'Model With Domestic and Wildlife');
    
    % shade dilution effect area 
    fill([fixed.p_W, 0, 0, fixed.p_W], [R0_actual, R0_actual, R0_cattle_only, R0_cattle_only], ...
        'r', 'FaceAlpha', 0.1, 'EdgeColor', 'none', 'DisplayName', 'Dilution Effect (how much R_0 can be overestimated by)');
    
    title('Dilution Effect of Wildlife Population', 'Fontsize', 25);
    xlabel('Proportion Wildlife is of Total Host Biomass (p_W)', 'Fontsize', 21);
    ylabel('Basic Reproduction Number (R_0)', 'Fontsize', 21);
    xlim([0 1]);
    ylim([0 ceil(R0_cattle_only) + 5]);
    grid on;
    legend('Location', 'NorthEast');
end


%Objective Functions (Log-Transformed Ordinary Least Squares with Overflow Protection)
function error = Log_SSE_Phase1(params, data, fixed)
    t_span = [0, max(data.time_days)];
    [t_out, y_out] = Run_NWS_Model(t_span, params, fixed, 1);
    
    if isempty(y_out) || size(y_out, 1) < 2 || any(isnan(y_out(:))) || any(isinf(y_out(:))) || max(t_out) < max(data.time_days) - 1
        error = 1e15; 
        return;
    end
    
    sim_deaths = interp1(t_out, y_out(:, 13), data.time_days, 'linear', 'extrap'); 
    error = sum( (log(data.cum_deaths + 1) - log(abs(sim_deaths) + 1)).^2 );
end

function error = Log_SSE_Phase2(params, data, fixed)
    t_span = [0, max(data.time_days)];
    [t_out, y_out] = Run_NWS_Model(t_span, params, fixed, 2);
    
    if isempty(y_out) || size(y_out, 1) < 2 || any(isnan(y_out(:))) || any(isinf(y_out(:))) || max(t_out) < max(data.time_days) - 1
        error = 1e15; 
        return;
    end
    
    sim_cases = interp1(t_out, y_out(:, 14), data.time_days, 'linear', 'extrap'); 
    
    % calc individual squared errors in log space
    individual_errors = (log(data.cum_cases + 1) - log(abs(sim_cases) + 1)).^2;
    
    % add a heavy weight (10x) to the final data point since it is peak we want to capture
    individual_errors(end) = individual_errors(end) * 10;
    
    error = sum(individual_errors);
end


%%%%%% ode sim and model system %%%%%%
function [t_out, y_out] = Run_NWS_Model(t_span, opt_params, f, phase)
    % Initialize states: [U_D, S_D, I_D, U_W, S_W, I_W, E_D, E_W, L_D, L_W, P, A, Cum_Dead_W, Cum_Inc_D]
    y0 = zeros(1, 14);
    
    if phase == 1
       % Key Deer (Closed system, completely naive population)
        y0(4) = 0;   % U_W (0 protected deer on Day 0)
        y0(5) = 997; % S_W (All remaining deer are susceptible)
        y0(6) = 3;   % I_W (Initial infections)
        
        y0(8) = 100; y0(10) = 200;          % E_W, L_W
        y0(11) = 500; y0(12) = opt_params(4);         
        y0(13) = 3;                         
        
        f.beta_W = opt_params(1);
        f.alpha_W = opt_params(2);
        f.kappa = opt_params(3);
        f.beta_D = 0; % Unused in Phase 1
        f.tau_D = 0; 
        f.p_W = 1.0; 
        
        %SIT spline definition (Key Deer)
        t_ms = [0, 106, 120, 200];
        M_ms = [0,   0, 1.5e6, 1.5e6];
        f.MS_interp = griddedInterpolant(t_ms, M_ms, 'pchip', 'nearest');

    elseif phase == 2
        %WAHIS Central America Invasion Front (naive host populations)
        % local vanguard cattle: 200,000
        y0(1) = 0;       % U_D 
        y0(2) = 200000;  % S_D (Vanguard cows susceptible)
        y0(3) = 0;       % I_D (FIX: No cattle infected on Day 0. Wait for wildlife spillover)
        
        % local vanguard wildlife: 50,000
        y0(4) = 0;       % U_W 
        y0(5) = 50000;   % S_W (Vanguard wildlife susceptible)
        y0(6) = 0;       % I_W (Vanguard silent spread starts in wildlife)
        
        %vector initialization
        y0(11) = 0;                
        y0(12) = opt_params(4);    
        y0(14) = 0;      % Cum_Inc_D start at exactly 0, matching day 182 data
        
        f.beta_D = opt_params(1);
        f.tau_D = opt_params(2);
        f.p_W = opt_params(3); 
        
        % SIT spline north Invasion front
        % t_ms = [0, 400, 401,   730,    1100,  2000];
        % M_ms = [0,   0, 2.1e6, 2.1e6, 100e6, 100e6];
        % t_ms =[0, 365, 430,    600,    1000,    2000];
        % M_ms= [0,   0, 5e3,    5e4,    8.85e7, 8.85e7];
        % f.MS_interp = griddedInterpolant(t_ms, M_ms, 'pchip', 'nearest');

        %base SIT spline timelinine 
        t_ms = [0, 365, 430, 600, 1000, 2000];
        M_ms = [0,   0, 5e3, 5e4, 8.85e7, 8.85e7];
        
        % apply temporal shift if in that scenario analysis 
        if isfield(f, 't_shift')
            % shift active deployment nodes indices 2 through 5
            t_ms(2:5) = t_ms(2:5) + f.t_shift;
        end
        f.MS_interp = griddedInterpolant(t_ms, M_ms, 'pchip', 'nearest');

    end

    %options using stiff solver with max step size to catch SIT events
    % options = odeset('RelTol', 1e-4, 'AbsTol', 1e-6, 'MaxStep', 1.0, 'NonNegative', 1:12);
    % [t_out, y_out] = ode15s(@(t, y) NWS_Equations(t, y, f, phase), t_span, y0, options);
    options = odeset('RelTol', 1e-4, 'AbsTol', 1e-8, 'MaxStep', 0.5, 'NonNegative', 1:12);
    
    [t_out, y_out] = ode15s(@(t, y) NWS_Equations(t, y, f, phase), t_span, y0, options);
end


function dydt = NWS_Equations(t, y, f, phase)
    dydt = zeros(14, 1);
    %unnpack variables
    U_D = y(1); S_D = y(2); I_D = y(3);
    U_W = y(4); S_W = y(5); I_W = y(6);
    E_D = y(7); E_W = y(8);
    L_D = y(9); L_W = y(10);
    P   = y(11); A  = y(12);
    alpha_D = 0.05;
    
    % aggregate populations
    N_D = U_D + S_D + I_D;
    N_W = U_W + S_W + I_W;
    
    %spatial Allocation 
    p_W = f.p_W;
    p_D = 1 - p_W;
    
    %herd replacement rates 
    Lambda_D = f.mu_D * N_D + (f.mu_D + alpha_D) * I_D; 
    Lambda_W = f.mu_W * N_W + (f.mu_W + f.alpha_W) * I_W;
    
    %densities or perceived host landscapes
    denom_D = N_D + (f.c - 1) * I_D + f.epsilon;
    denom_W = N_W + (f.c - 1) * I_W + f.epsilon;
    
    %SIT release (pre-computed pchip)
    M_S = f.MS_interp(t);

    %domestic hosts i=D 
    force_inf_D = f.beta_D * (p_D * A) * (S_D / denom_D);
    
    dydt(1) = Lambda_D - f.rho_D * U_D + f.omega_D * S_D - f.mu_D * U_D; 
    dydt(2) = f.rho_D * U_D - force_inf_D - f.omega_D * S_D - f.mu_D * S_D + f.tau_D * I_D;
    dydt(3) = force_inf_D - f.tau_D * I_D - (f.mu_D + alpha_D) * I_D;
    
    %wildlife hosts i=W
    force_inf_W = f.beta_W * (p_W * A) * (S_W / denom_W);
    dydt(4) = Lambda_W - f.rho_W * U_W + f.omega_W * S_W - f.mu_W * U_W; 
    dydt(5) = f.rho_W * U_W - force_inf_W - f.omega_W * S_W - f.mu_W * S_W; % tau_W = 0
    dydt(6) = force_inf_W - (f.mu_W + f.alpha_W) * I_W;

    %vector dynamics
    dydt(7) = f.phi * (p_D * A) * ((S_D + f.c * I_D) / denom_D) - (f.mu_E + f.delta_E) * E_D;
    dydt(8) = f.phi * (p_W * A) * ((S_W + f.c * I_W) / denom_W) - (f.mu_E + f.delta_E) * E_W;
    
    dydt(9) = f.mu_E * E_D - (f.mu_L + f.delta_L) * L_D - f.kappa * L_D * (L_D / (I_D + f.eta)) - (f.tau_D + f.mu_D + alpha_D) * L_D;
    dydt(10)= f.mu_E * E_W - (f.mu_L + f.delta_L) * L_W - f.kappa * L_W * (L_W / (I_W + f.eta)) - (f.mu_W + f.alpha_W) * L_W;
    
    dydt(11)= f.mu_L * (L_D + L_W) - (f.mu_P + f.delta_P) * P;
    
    %allee effect equation (epsilon retained for ODE solver stability representing piecewise)
    dydt(12)= 0.5 * f.mu_P * P * (A / (A + M_S + f.epsilon)) - f.delta_A * A;

    %cumulative tracking 
    dydt(13) = f.alpha_W * I_W; %cumulative Key Deer Deaths
    dydt(14) = force_inf_D;     %cumulative domestic cases
end