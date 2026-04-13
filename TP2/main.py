# main.py
import subprocess
#Uso de subprocesos para ejecutar cada script ya que son independientes 
subprocess.run(["python", "parte1.py"])
subprocess.run(["python", "parte2.py"])
subprocess.run(["python", "parte3.py"])