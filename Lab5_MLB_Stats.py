import csv
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt

def read_csv_data(file_path):

    rows = []
    
    try:
        with open(file_path, mode='r', newline='', encoding='utf-8') as file:
            reader = csv.reader(file)
            header = next(reader)  # Skip and store header
            print(f"Header: {header}")
            
            for row_num, row in enumerate(reader, start=2):
                try:
                    year = int(row[0])
                    team = row[1]
                    league = row[2]
                    player = row[3]
                    salary = float(row[4])
                    
                    rows.append({
                        "Year": year,
                        "Team": team,
                        "League": league,
                        "Player": player,
                        "Salary": salary
                    })
                    
                except (ValueError, IndexError) as e:
                    print(f"Warning: Skipping row {row_num} due to error: {e}")
                    continue
                    
    except FileNotFoundError:
        print(f"Error: File '{file_path}' not found.")
        return None
    except Exception as e:
        print(f"Error reading file: {e}")
        return None
        
    return rows

def calculate_average_salary(data):
    if not data:
        return None
    
    salaries = [row["Salary"] for row in data]
    avg_salary = np.mean(salaries)
    
    print(f"Number of records: {len(salaries)}")
    print(f"Average salary: ${avg_salary:,.2f}")
    print(f"Min salary: ${np.min(salaries):,.2f}")
    print(f"Max salary: ${np.max(salaries):,.2f}")
    
    return avg_salary, salaries

def perform_linear_regression(data):
    years = np.array([row["Year"] for row in data])
    salaries = np.array([row["Salary"] for row in data])
    
    slope, intercept, r_value, p_value, std_err = stats.linregress(years, salaries)
    
    print("\n--- Linear Regression Results ---")
    print(f"Slope: {slope:.2f}")
    print(f"Intercept: {intercept:.2f}")
    print(f"R-squared: {r_value**2:.4f}")
    print(f"P-value: {p_value:.4f}")
    print(f"Standard error: {std_err:.4f}")
    
    return slope, intercept, r_value, years, salaries

def plot_results(years, salaries, slope, intercept):
    plt.figure(figsize=(12, 8))
    
    plt.scatter(years, salaries, alpha=0.5, s=20, label='Actual Salaries')
    
    regression_line = slope * years + intercept
    plt.plot(years, regression_line, color='red', linewidth=2, 
             label=f'Regression Line (y = {slope:.2f}x + {intercept:.2f})')
    
    plt.xlabel('Year', fontsize=12)
    plt.ylabel('Salary ($)', fontsize=12)
    plt.title('MLB Salaries Linear Regression Analysis', fontsize=14)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.gca().yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))
    
    plt.savefig('read-salaries.png', dpi=300, bbox_inches='tight')
    plt.show()

def analyze_regression_quality(r_value, slope, data):
    print("\n--- Regression Quality Analysis ---")
    
    r_squared = r_value ** 2
    print(f"R-squared = {r_squared:.4f}")
    
    if r_squared > 0.7:
        print("✓ Strong correlation: Model explains most of the variance")
    elif r_squared > 0.5:
        print("○ Moderate correlation: Model explains some variance")
    elif r_squared > 0.3:
        print("○ Weak correlation: Model explains little variance")
    else:
        print("✗ Very weak correlation: Model doesn't explain much variance")
    
    print(f"Slope: ${slope:.2f} per year")
    print("This means salaries increase by about ${:,.0f} each year on average".format(slope))
    
    avg_salary = np.mean([row["Salary"] for row in data])
    annual_increase_pct = (slope / avg_salary) * 100
    print(f"Average annual increase: {annual_increase_pct:.2f}%")

def main():
    file_path = "Salaries.csv" 
    data = read_csv_data(file_path)
    if data is None:
        print("Failed to read data. Exiting.")
        return
    
    avg_salary, all_salaries = calculate_average_salary(data)
    
    if avg_salary is None:
        print("No salary data to analyze.")
        return
    
    slope, intercept, r_value, years, salaries = perform_linear_regression(data)
    
    analyze_regression_quality(r_value, slope, data)

    plot_results(years, salaries, slope, intercept)
    print("Plot saved as 'read-salaries.png'")

if __name__ == "__main__":
    main()