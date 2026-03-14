An important point that many people miss and later face trouble with is forgetting to open a TCP connection in their node. In whichever port you are going to run the training make sure it's allowed to use TCP
To check:-
1.  Run temprorary port lister:- nc -l PORT on server machine then from client machine do :- nc -zv SERVER_IP PORT --> If this succeeded then TCP is allowed on the PORT on SERVER_IP, if fails:-
 1. Check if firewall if active:- sudo ufw status --> if this gives inactive:-
 then check iptables :- sudo iptables -L --> if this something which having:- IN_public , INPUT_ZONES, FWDI_public, FWDO_public then you have firewalld that internally using iptables.
Open the port in iptables:- sudo iptables -I INPUT -p tcp --dport 29500 -j ACCEPT
For opening range of port:- sudo iptables -I INPUT -p tcp --dport 5001:5100 -j ACCEPT
