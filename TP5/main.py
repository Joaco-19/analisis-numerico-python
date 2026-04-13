import subprocess
import sys
import os

def run_script(script_name):
    script_path = os.path.join(os.path.dirname(__file__), script_name)
    try:
        subprocess.run([sys.executable, script_path], check=True)
    except subprocess.CalledProcessError as e:
        print(f"Error al ejecutar {script_name}: {e}")

def main():
    
    scripts = ["ejercicio1.py", "TP5ejercicio1.py", "TP5ejercicio2.py"]
    for script in scripts:
        print(f"\nEjecutando {script}...\n")
        run_script(script)

if __name__ == "__main__":
    main()
