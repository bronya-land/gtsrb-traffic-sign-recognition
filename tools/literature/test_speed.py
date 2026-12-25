import requests, time
urls={
 'train':'https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/GTSRB-Training_fixed.zip',
 'test':'https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/GTSRB_Final_Test_Images.zip',
 'gt':'https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/GTSRB_Final_Test_GT.zip',
}
for name,url in urls.items():
    try:
        t=time.time()
        r=requests.get(url,headers={'Range':'bytes=0-2097151'},timeout=30)
        dt=time.time()-t
        print(name, r.status_code, 'len', len(r.content), 'time', round(dt,2), 'speed_MBps', round(len(r.content)/1024/1024/max(dt,0.001),2), 'content-range', r.headers.get('Content-Range'), 'disposition', r.headers.get('Content-Disposition'))
    except Exception as e:
        print(name,'ERR',repr(e))
