# cs2220-project-30200252007
# Final Project

**Student:** Le Nguyen Phi Phi  
**Student ID:** 30200252007  
**Course:** TROY-CS 2220 A – Numerical Methods in Computing

## 1. Project overview
This project focuses on implementing numerical methods and applying them to engineering problems. The main tasks include solving linear systems, finding roots of nonlinear equations, interpolation, numerical differentiation, and Taylor series approximation.
Python is used for the implementation and analysis. The project also includes a chemical reactor model and calculations related to thermodynamic properties.

## 2. Project structure
```text
cs2220-project-30200252007/
├── README.md         
├── requirements.txt              
├── src/
│   ├── model.py                   
│   ├── linear_solvers.py        
│   ├── root_finders.py          
│   ├── interpolation.py         
│   └── differentiation.py       
├── notebooks/
│   └── main_analysis.ipynb      
├── data/                        
├── figures/                     
└── report/
    └── 10_30200252007_Le_Nguyen_Phi_Phi_Final_Report.docx 
```
The `src/` folder contains the implementations of the numerical methods. The main analysis is in `notebooks/main_analysis.ipynb`. The `data/` and `figures/` folders store the generated results, while the `report/` folder contains the final report.

## 3. Installation
The project uses Python libraries listed in `requirements.txt`. Install them with:
pip install -r requirements.txt

## 4. Running the project
Open `notebooks/main_analysis.ipynb` in Jupyter Notebook or Visual Studio Code.
Run the notebook using **Restart & Run All** to execute the analysis from the beginning. The notebook contains the calculations and generates the corresponding tables, CSV files, and figures.

## 5. Numerical methods and results
The project covers several numerical methods. Linear solvers are used to solve systems of equations, while root-finding methods are applied to nonlinear equations, including calculations based on the Peng–Robinson equation of state.
For interpolation, polynomial methods are used to estimate the vapor pressure of n-butane. The differentiation section examines finite difference approximations and their errors at different step sizes. Taylor series expansion is also used to approximate functions and evaluate the effect of expansion order on accuracy.
The chemical reactor model includes a mass balance calculation. The calculated mass balance error is approximately 3.55 × 10^(-15), indicating a small difference between the inlet and outlet mass flow rates.

## 6. Figures
The figures below show selected results from the numerical analysis
### Figure 1. CSTR concentrations
![CSTR Concentrations](figures/figure1_cstr_concentrations.png)

### Figure 2. Iterative convergence
![Iterative Solver Convergence](figures/figure2_linear_solver_convergence.png)

### Figure 3. Peng–Robinson isotherms
![Peng-Robinson Isotherms](figures/figure3_peng_robinson_isotherms.png)

### Figure 4. Butane Vapor pressure interpolation
![Vapor Pressure Interpolation](figures/figure4_vapor_pressure_interpolation.png)

### Figure 5. Finite difference error
![Finite Difference Error](figures/figure5_finite_difference_error.png)

### Figure 6. Taylor series expansion
![Compressibility Factor Taylor Expansion](figures/figure6_compressibility_taylor.png)

## 7. Final report
The final report presents the mathematical models, numerical methods, implementation, and results of the project.
File final report: [View Final Report](report/10_30200252007_Le_Nguyen_Phi_Phi_Final_Report.docx)
