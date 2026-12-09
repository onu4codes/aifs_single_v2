from ecmwfapi import ECMWFDataServer
ECMWFDataServer().retrieve({
    "class": "rd",
    "dataset": "research",
    "date": "19810501",
    "expver": "ix7j",
    "levtype": "sfc",
    "param": "140229",
    "step": "0",
    "stream": "wave",
    "target": "/tmp/test_wave_1981_notebook.grib",
    "time": "0",
    "type": "an",
})
