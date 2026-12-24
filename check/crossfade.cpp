// Matched times from two flame integrations. Blend display-light levels, never adjacent frames.
#include <cstdint>
#include <cmath>
#include <algorithm>
#include <fstream>
#include <vector>
#include <cstdio>
using namespace std;
constexpr int n=1920*1080*3;
vector<unsigned char> frame(const char* file) {
  ifstream f(file,ios::binary);string magic;int w,h,m;
  if(!(f>>magic>>w>>h>>m)||magic!="P6"||w!=1920||h!=1080||m!=65535||f.get()!='\n') throw 1;
  vector<unsigned char> pixels(n*2);
  if(!f.read((char*)pixels.data(),2*n)||f.peek()!=EOF)throw 2;
  return pixels;
}
int main(int argc,char**argv){
  if(argc!=6)return 2;
  auto a=frame(argv[1]), b=frame(argv[2]);
  double u=stod(argv[4])/stod(argv[5]);u=u*u*(3.-2.*u);
  vector<double> lut(65536);
  for(int i=0;i<=65535;++i)lut[i]=pow(i/65535.,2.2);
  for(int k=0;k<2*n;k+=2){
    int x=a[k]*256+a[k+1],y=b[k]*256+b[k+1];
    if(x==y) continue;
    int z=clamp<int>(lround(65535.*pow(lut[x]*(1-u)+lut[y]*u,1./2.2)),0,65535);
    a[k]=z>>8;a[k+1]=z&255;
  }
  string tmp=string(argv[3])+".part";
  ofstream out(tmp,ios::binary);
  out<<"P6\n1920 1080\n65535\n";out.write((const char*)a.data(),2*n);out.close();
  return !out||rename(tmp.c_str(),argv[3]) ? 1:0;
}
