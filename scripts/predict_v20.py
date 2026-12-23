from three_phase_trap.predict_v19 import *
if __name__=='__main__':
    for name in C['spectra']:
        for m in MASSES:
            y=predict(name,m,512)
            print(name,m,(y<0).mean(),flush=True)
    for name in C['spectra']:
        for m in json.loads((OUT/'grid.json').read_text())['zoom'][1:-1]:
            predict(name,m,512)
    predict('S44',REF,512,True)
