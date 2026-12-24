// Read native renderer output (PPM 8/16-bit, big endian), not the delivery codec.
// Example: motion_qc /path/shot pencil 0 480 1920 1080 exr > stats.csv
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>
namespace fs=std::filesystem;
using namespace std;
struct Stat {int i;double y,dy,chg,clip,white,black,hf,acc;};
[[noreturn]] static void bad(const string& s){fprintf(stderr,"QC failure: %s\n",s.c_str());exit(1);}
int main(int argc,char**argv){
 if (argc<7) bad("directory scene start end width height [exr]");
 string root=argv[1],scene=argv[2];int first=atoi(argv[3]),end=atoi(argv[4]),w=atoi(argv[5]),h=atoi(argv[6]);
 if(first<0 || end<=first || w<2 || h<2) bad("invalid geometry");
 size_t n=size_t(w)*h;vector<unsigned char> px,prev;vector<float> y(n),old(n),old2(n);
 // The locked camera sees a stationary plunger before contact, at its stop, and
 // after unlatching. The nose view replays the same stroke 10 frames later in
 // its clock. With fixed sampling these exposures are byte-identical by design.
 const bool stroke = (scene=="penintro" || (scene=="pen" && fs::path(root).filename()=="click-piston02"));
 int held=0;
 vector<Stat> all;puts("frame,meanY,dMean,absChange,clipPct,whitePct,blackPct,spatial,acceleration");
 for(int f=first;f<end;f++){
   char tag[20];snprintf(tag,sizeof tag,"_%05d",f);string base=root+"/"+scene+tag,fn=base+".ppm";
   FILE *fp=fopen(fn.c_str(),"rb"); if(!fp) bad("missing "+fn);
   int x=0,z=0,m=0;if(fscanf(fp,"P6 %d %d %d",&x,&z,&m)!=3||fgetc(fp)!='\n'||x!=w||z!=h||(m!=65535&&m!=255)) bad("header: "+fn);
   px.resize(n*(m==255?3:6)); if(fread(px.data(),1,px.size(),fp)!=px.size()||fgetc(fp)!=EOF)bad("partial: "+fn);fclose(fp);
   if(argc>7 && string(argv[7])=="exr"){
     string ef=base+".exr";FILE* e=fopen(ef.c_str(),"rb");uint32_t magic=0;
     if(!e||fread(&magic,4,1,e)!=1||magic!=20000630u||fs::file_size(ef)<1000)bad("missing or corrupt EXR header: "+ef);fclose(e);
   }
   if(px==prev){
     if(!stroke || !((f>=2 && f<=6) || (f>=36 && f<=38) || (f>=56 && f<=59) || (f>=62 && f<=66) || (f>=86 && f<=88)))bad("repeated frame: "+fn);
     ++held;
   }
   double mean=0,chg=0,spatial=0,acc=0,s=255./m;long long clip=0,white=0,black=0;
   for(size_t k=0;k<n;k++){
     auto get=[&](size_t i){return m==255?double(px[i]):(px[i*2]*256+px[i*2+1])*s;};
     double r=get(k*3),g=get(k*3+1),b=get(k*3+2),v=.2126*r+.7152*g+.0722*b;
     y[k]=float(v);mean+=v;clip+=max({r,g,b})>254.5;white+=min({r,g,b})>249.0;black+=max({r,g,b})<1.0;
     if(k>=size_t(w)&&k%w) spatial+=abs(v-.5*(y[k-w]+y[k-1]));
     if(f>first) chg+=abs(v-old[k]);if(f>first+1)acc+=abs(v-2.*old[k]+old2[k]);
   }
   mean/=n;if(mean<.01||mean>254.99)bad("blank "+fn);
   Stat a{f,mean,all.empty()?0:mean-all.back().y,chg/n,100.*clip/n,100.*white/n,100.*black/n,spatial/n,acc/n};
   printf("%d,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f\n",f,a.y,a.dy,a.chg,a.clip,a.white,a.black,a.hf,a.acc);
   all.push_back(a);prev.swap(px);old2.swap(old);old.swap(y);
 }
 fprintf(stderr,"%s %d checked frames [%d,%d) %dx%d, %d still exposures at mechanical stops\n",scene.c_str(),end-first,first,end,w,h,held);
 for(auto [name,field]:vector<pair<const char*,double Stat::*>>{{"Luma delta",&Stat::dy},{"Image delta",&Stat::chg},{"2nd difference",&Stat::acc},{"Clipped channel %",&Stat::clip},{"White %",&Stat::white}}){
   auto copy=all; sort(copy.begin(),copy.end(),[&](const Stat&a,const Stat&b){return abs(a.*field)>abs(b.*field);});
   fprintf(stderr,"%s: median %.3f ; max",name,abs(copy[copy.size()/2].*field));
   for(int i=0;i<min(4,int(copy.size()));i++)fprintf(stderr," %.3f@%04d",copy[i].*field,copy[i].i);fputc('\n',stderr);
 }
 for(int i=6;i+6<int(all.size());i++){
   double base=0;for(int j=-5;j<=5;j++)if(j)base+=all[i+j].chg/10;
   if(all[i].chg>max(1.5,2.5*base))fprintf(stderr,"INSPECT discontinuity: %d %.3f vs local %.3f\n",all[i].i,all[i].chg,base);
 }
}
